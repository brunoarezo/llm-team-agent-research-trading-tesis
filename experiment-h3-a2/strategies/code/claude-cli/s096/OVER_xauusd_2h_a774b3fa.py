import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "h_start": (18, 23, "int"),
    "atr_n": (7, 30, "int"),
    "k": (0.7, 2.5, "float"),
    "hold_bars": (3, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, h_start, atr_n, k, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hour_close = df.index.hour
    h_start_mod = int(h_start) % 24
    window_end = (h_start_mod + 2) % 24
    if h_start_mod < window_end:
        in_window = (hour_close >= h_start_mod) & (hour_close < window_end)
    else:
        in_window = (hour_close >= h_start_mod) | (hour_close < window_end)
    in_window = pd.Series(in_window, index=df.index)

    ratio = tr / atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["tr_atr_ratio"] = ratio
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, h_start, atr_n, k, hold_bars):
    ind = indicators(df, h_start, atr_n, k, hold_bars)

    ratio = ind["tr_atr_ratio"]
    in_window = ind["in_window"].astype(bool)

    condition_calm = ratio <= k
    valid = ind["atr"].notna()

    entries = in_window & condition_calm & valid
    entries = entries.fillna(False)

    hold_bars_int = int(hold_bars)
    entry_idx = np.flatnonzero(entries.values)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    for i in entry_idx:
        exit_pos = i + hold_bars_int
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    entries = pd.Series(entries.values, index=df.index)

    return entries, exits