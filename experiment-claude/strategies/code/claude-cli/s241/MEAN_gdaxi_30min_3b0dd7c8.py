import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_k": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "n_tendencia": (10, 80, "int"),
    "hold_bars": (2, 8, "int"),
    "sl_atr": (1.0, 4.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, gap_k, atr_n, n_tendencia, hold_bars, sl_atr):
    open_ = df["open"]
    close = df["close"]
    prev_close = close.shift(1)

    atr = _atr(df, atr_n)
    # ATR usado para comparar la barra actual: el conocido al cierre de la
    # barra anterior (no incluye la barra actual, evita fuga de información).
    atr_ref = atr.shift(1)

    bar_return = (close - open_) / open_
    gap_threshold = -gap_k * (atr_ref / prev_close)

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()
    sma_tendencia_ref = sma_tendencia.shift(1)

    gap_bajista_relevante = bar_return < gap_threshold
    tendencia_intacta = close > sma_tendencia_ref

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["atr_ref"] = atr_ref
    out["gap_threshold"] = gap_threshold
    out["sma_tendencia_ref"] = sma_tendencia_ref
    out["gap_bajista_relevante"] = gap_bajista_relevante.astype(float)
    out["tendencia_intacta"] = tendencia_intacta.astype(float)
    return out


def generate_signals(df, gap_k, atr_n, n_tendencia, hold_bars, sl_atr):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, gap_k, atr_n, n_tendencia, hold_bars, sl_atr)

    entry_condition = (
        ind["gap_bajista_relevante"].fillna(0).astype(bool)
        & ind["tendencia_intacta"].fillna(0).astype(bool)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr_ref_arr = ind["atr_ref"].to_numpy()
    entry_arr = entry_condition.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = (not np.isnan(stop_price)) and (low_arr[i] <= stop_price)
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan
            continue

        if entry_arr[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            atr_val = atr_ref_arr[i]
            if not np.isnan(atr_val):
                stop_price = entry_price - sl_atr * atr_val
            else:
                stop_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits