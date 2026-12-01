import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_short": (3, 15, "int"),
    "atr_long": (20, 80, "int"),
    "comp_ratio": (0.4, 0.9, "float"),
    "range_n": (10, 40, "int"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, atr_short, atr_long, comp_ratio, range_n, hold_max):
    atr_s = _atr(df, atr_short)
    atr_l = _atr(df, atr_long)
    atr_ratio = atr_s / atr_l

    is_compressed = atr_ratio < comp_ratio

    range_high = df["high"].rolling(range_n, min_periods=range_n).max()
    range_low = df["low"].rolling(range_n, min_periods=range_n).min()

    prev_range_high = range_high.shift(1)
    prev_range_low = range_low.shift(1)
    prev_compressed = is_compressed.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr_s
    out["atr_long"] = atr_l
    out["atr_ratio"] = atr_ratio
    out["is_compressed"] = is_compressed
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["prev_range_high"] = prev_range_high
    out["prev_range_low"] = prev_range_low
    out["prev_compressed"] = prev_compressed
    return out


def generate_signals(df, atr_short, atr_long, comp_ratio, range_n, hold_max):
    ind = indicators(df, atr_short, atr_long, comp_ratio, range_n, hold_max)

    close = df["close"]

    breakout = (close > ind["prev_range_high"]) & ind["prev_compressed"].fillna(False)

    valid = ind["atr_ratio"].notna() & ind["prev_range_high"].notna() & ind["prev_compressed"].notna()
    entries = breakout & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    atr_ratio_vals = ind["atr_ratio"].to_numpy()
    range_low_vals = ind["range_low"].to_numpy()
    close_vals = close.to_numpy()
    entries_vals = entries.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            ratio = atr_ratio_vals[i]
            rlow = range_low_vals[i]
            c = close_vals[i]

            expansion_done = (not np.isnan(ratio)) and ratio > 1.0
            broke_down = (not np.isnan(rlow)) and c < rlow
            timed_out = bars_held >= hold_max

            if expansion_done or broke_down or timed_out:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits