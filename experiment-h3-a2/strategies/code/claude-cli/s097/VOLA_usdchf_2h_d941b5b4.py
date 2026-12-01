import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 21, "int"),
    "rank_n": (40, 150, "int"),
    "pct_bajo": (0.10, 0.35, "float"),
    "break_n": (10, 40, "int"),
    "hold_max": (10, 60, "int"),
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
    return tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()


def _rolling_percentile(series, rank_n):
    def rank_last(window):
        if np.isnan(window[-1]):
            return np.nan
        valid = window[~np.isnan(window)]
        if len(valid) < 2:
            return np.nan
        last = valid[-1]
        return (valid < last).sum() / (len(valid) - 1)

    min_p = max(2, rank_n // 4)
    return series.rolling(rank_n, min_periods=min_p).apply(rank_last, raw=True)


def indicators(df, atr_n, rank_n, pct_bajo, break_n, hold_max):
    atr = _atr(df, atr_n)
    atr_pct = _rolling_percentile(atr, rank_n)

    high_break = df["high"].rolling(break_n, min_periods=break_n).max().shift(1)
    low_break = df["low"].rolling(break_n, min_periods=break_n).min().shift(1)

    compresion_activa = atr_pct < pct_bajo
    compresion_prev = compresion_activa.shift(1).fillna(False).astype(bool)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["high_break"] = high_break
    out["low_break"] = low_break
    out["compresion_activa"] = compresion_activa
    out["compresion_prev"] = compresion_prev
    return out


def generate_signals(df, atr_n, rank_n, pct_bajo, break_n, hold_max):
    ind = indicators(df, atr_n, rank_n, pct_bajo, break_n, hold_max)

    close = df["close"]
    atr_pct = ind["atr_pct"]
    high_break = ind["high_break"]
    low_break = ind["low_break"]
    compresion_prev = ind["compresion_prev"]

    entries = compresion_prev & (close > high_break)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_idx = -1
    stop_level = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_pct_arr = atr_pct.to_numpy()
    low_break_arr = low_break.to_numpy()

    for i in range(n):
        if in_pos:
            expansion_pagada = (not np.isnan(atr_pct_arr[i])) and atr_pct_arr[i] > 0.5
            stop_hit = (not np.isnan(stop_level)) and close_arr[i] < stop_level
            tiempo_max = (i - entry_idx) >= hold_max

            if expansion_pagada or stop_hit or tiempo_max:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1
                stop_level = np.nan
                continue

        if not in_pos and entries_arr[i]:
            in_pos = True
            entry_idx = i
            stop_level = low_break_arr[i]

    return entries, exits