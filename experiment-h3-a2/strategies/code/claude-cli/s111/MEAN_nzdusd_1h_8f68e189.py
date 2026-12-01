import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (2, 8, "int"),
    "n": (10, 60, "int"),
    "hold_max": (5, 80, "int"),
    "range_factor": (0.5, 1.5, "float"),
}


def indicators(df, m, n, hold_max, range_factor):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_range = high - low
    sma = close.rolling(window=n, min_periods=n).mean()
    down = (close.diff() < 0).astype(float)
    down_count = down.rolling(window=m, min_periods=m).sum()
    range_ref = bar_range.shift(m - 1)
    range_threshold = range_ref * range_factor

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["bar_range"] = bar_range
    out["range_ref"] = range_ref
    out["range_threshold"] = range_threshold
    out["down_count"] = down_count
    out["hold_max"] = hold_max
    return out


def generate_signals(df, m, n, hold_max, range_factor):
    close = df["close"]
    high = df["high"]

    bar_range = high - df["low"]
    sma = close.rolling(window=n, min_periods=n).mean()
    down = close.diff() < 0
    descending_seq = down.rolling(window=m, min_periods=m).sum() == m
    range_ref = bar_range.shift(m - 1)
    range_contraction = bar_range < (range_ref * range_factor)
    below_sma = close < sma

    entry_raw = (
        descending_seq
        & range_contraction
        & below_sma
        & range_ref.notna()
        & sma.notna()
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_raw_vals = entry_raw.values
    close_vals = close.values
    high_vals = high.values
    sma_vals = sma.values

    position_open = False
    entry_high = np.nan
    bars_held = 0

    for i in range(len(df)):
        if not position_open:
            if entry_raw_vals[i]:
                entries.iloc[i] = True
                position_open = True
                entry_high = high_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            c = close_vals[i]
            s = sma_vals[i]
            exit_cond = (
                c > entry_high
                or (not np.isnan(s) and c > s)
                or bars_held >= hold_max
            )
            if exit_cond:
                exits.iloc[i] = True
                position_open = False

    return entries, exits