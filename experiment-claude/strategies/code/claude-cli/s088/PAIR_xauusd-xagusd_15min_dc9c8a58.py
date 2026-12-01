import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "atr_n": (5, 30, "int"),
    "d_entry": (0.5, 4.0, "float"),
    "d_exit": (0.05, 1.5, "float"),
    "max_hold": (5, 100, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n).mean()


def indicators(df_a, df_b, lookback, atr_n, d_entry, d_exit, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    atr_a = _atr(df_a, atr_n)
    atr_b = _atr(df_b, atr_n)

    r_a = (close_a - close_a.shift(lookback)) / atr_a
    r_b = (close_b - close_b.shift(lookback)) / atr_b

    d = r_a - r_b

    out = pd.DataFrame(index=df_a.index)
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    return out


def generate_signals(df_a, df_b, lookback, atr_n, d_entry, d_exit, max_hold):
    ind = indicators(df_a, df_b, lookback, atr_n, d_entry, d_exit, max_hold)
    d = ind["d"]

    entries_long = pd.Series(False, index=d.index)
    exits_long = pd.Series(False, index=d.index)
    entries_short = pd.Series(False, index=d.index)
    exits_short = pd.Series(False, index=d.index)

    d_vals = d.values
    n = len(d_vals)

    position = 0  # 0 = flat, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        val = d_vals[i]
        if np.isnan(val):
            continue

        if position == 0:
            if val < -d_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif val > d_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(val) < d_exit or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(val) < d_exit or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short