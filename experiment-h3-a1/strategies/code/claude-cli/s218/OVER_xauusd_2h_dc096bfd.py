import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (18, 23, "int"),   # hora UTC del cierre de la sesión americana de contado
    "hold_bars": (2, 12, "int"),     # barras de 2h mantenidas hasta la reapertura europea
    "stop_atr": (0.5, 4.0, "float"), # múltiplo de ATR para el stop de protección
    "atr_n": (5, 30, "int"),         # nº de barras para el ATR usado en el stop
}


def indicators(df, close_hour, hold_bars, stop_atr, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    is_target_hour = hour == close_hour

    data_valid = df[["open", "high", "low", "close"]].notna().all(axis=1)
    prev_valid = data_valid.shift(1).fillna(False)

    time_diff = df.index.to_series().diff()
    median_delta = time_diff.median()
    no_gap = time_diff <= (median_delta * 1.5)
    no_gap.iloc[0] = False

    calendar_ready = prev_valid & no_gap
    raw_entry = is_target_hour & calendar_ready & atr.notna()

    entry_price_ref = close.where(raw_entry).ffill()
    entry_atr_ref = atr.where(raw_entry).ffill()
    stop_price_ref = entry_price_ref - stop_atr * entry_atr_ref
    unrealized_return = (close - entry_price_ref) / entry_price_ref

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["hour"] = hour
    out["raw_entry_signal"] = raw_entry.astype(float)
    out["entry_price_ref"] = entry_price_ref
    out["stop_price_ref"] = stop_price_ref
    out["unrealized_return"] = unrealized_return
    return out


def generate_signals(df, close_hour, hold_bars, stop_atr, atr_n):
    ind = indicators(df, close_hour, hold_bars, stop_atr, atr_n)

    raw_entry = ind["raw_entry_signal"].astype(bool).to_numpy()
    atr_vals = ind["atr"].to_numpy()
    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_idx = -1

    for i in range(n):
        if not position_open:
            if raw_entry[i]:
                position_open = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                entries[i] = True
        else:
            bars_since = i - entry_idx
            stop_price = entry_price - stop_atr * entry_atr
            hit_stop = low_vals[i] <= stop_price
            hit_time = bars_since >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                position_open = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s