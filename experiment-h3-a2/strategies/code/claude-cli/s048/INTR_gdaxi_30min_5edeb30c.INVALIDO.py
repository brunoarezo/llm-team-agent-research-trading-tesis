import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 4.0, "float"),
    "atr_n": (5, 40, "int"),
    "sma_larga": (20, 200, "int"),
    "hold_bars": (1, 12, "int"),
}


def _session_ids(df):
    """Devuelve (session_id, bar_num_in_session) usando solo información pasada."""
    idx_dates = df.index.normalize()
    session_date = pd.Series(idx_dates, index=df.index)
    session_change = session_date.ne(session_date.shift(1))
    if len(session_change) > 0:
        session_change.iloc[0] = True
    session_id = session_change.cumsum()
    bar_num = session_id.groupby(session_id).cumcount()
    return session_id, bar_num


def indicators(df, k, atr_n, sma_larga, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # ATR "reciente" previo a la barra evaluada: evita que la propia barra
    # anómala infle el umbral que la juzga.
    atr_prev = atr.shift(1)
    atr_norm = atr_prev / open_

    sma = close.rolling(sma_larga, min_periods=sma_larga).mean()

    ret_bar = close / open_ - 1.0
    bar_range = (high - low)
    range_pos = (close - low) / bar_range.replace(0, np.nan)

    session_id, bar_num = _session_ids(df)
    first_bar_mask = bar_num == 0
    second_bar_mask = bar_num == 1

    session_low0 = low.where(first_bar_mask).ffill()

    cond_gap = ret_bar < (-k * atr_norm)
    cond_range = range_pos < 0.33
    cond_trend = close > sma

    first_bar_signal = cond_gap & cond_range & cond_trend & first_bar_mask
    entry_trigger = (
        first_bar_signal.shift(1).fillna(False).astype(bool) & second_bar_mask
    )

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["atr_norm"] = atr_norm
    out["ret_bar"] = ret_bar
    out["range_pos"] = range_pos
    out["sma"] = sma
    out["bar_num_in_session"] = bar_num
    out["first_bar_mask"] = first_bar_mask
    out["second_bar_mask"] = second_bar_mask
    out["cond_gap"] = cond_gap
    out["cond_range"] = cond_range
    out["cond_trend"] = cond_trend
    out["session_low0"] = session_low0
    out["first_bar_signal"] = first_bar_signal
    out["entry_trigger"] = entry_trigger
    return out


def generate_signals(df, k, atr_n, sma_larga, hold_bars):
    ind = indicators(df, k, atr_n, sma_larga, hold_bars)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_trigger = ind["entry_trigger"].fillna(False).to_numpy()
    session_low0 = ind["session_low0"].to_numpy()
    close_vals = df["close"].to_numpy()

    n = len(df)
    in_position = False
    entry_i = -1
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            if close_vals[i] < stop_level or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
        else:
            if entry_trigger[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                stop_level = session_low0[i]

    return entries, exits