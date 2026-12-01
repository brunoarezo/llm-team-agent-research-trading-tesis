import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_range": (10, 60, "int"),
    "range_mult": (1.5, 4.0, "float"),
    "close_pos": (0.15, 0.45, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_range, range_mult, close_pos, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    bar_range = high - low
    median_range = bar_range.rolling(window=n_range, min_periods=n_range).median()
    range_ratio = bar_range / median_range

    safe_range = bar_range.replace(0, np.nan)
    close_position = (close - low) / safe_range

    bar_return = close - open_

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    return out


def generate_signals(df, n_range, range_mult, close_pos, hold_max):
    ind = indicators(df, n_range, range_mult, close_pos, hold_max)

    range_ratio = ind["range_ratio"]
    close_position = ind["close_position"]
    bar_return = ind["bar_return"]

    capitulation = (
        (range_ratio > range_mult)
        & (close_position < close_pos)
        & (bar_return < 0)
    )
    capitulation = capitulation.fillna(False)

    entries = capitulation.copy()

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"]
    close = df["close"]

    in_position = False
    entry_idx = -1
    signal_high = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close.iloc[i] > signal_high or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                signal_high = np.nan
                # allow re-entry evaluation on this same bar going forward,
                # but do not enter on the same bar we just exited
                entries.iloc[i] = False
            else:
                entries.iloc[i] = False
        else:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                signal_high = high.iloc[i]

    return entries, exits