import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.5, 3.5, "float"),
    "range_window": (10, 80, "int"),
    "recovery_frac": (0.2, 0.7, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, range_mult, range_window, recovery_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    bar_range = high - low
    avg_range = bar_range.shift(1).rolling(window=range_window, min_periods=range_window).mean()

    range_ratio = bar_range / avg_range

    denom = bar_range.replace(0.0, np.nan)
    recovery_level = (close - low) / denom

    down_bar = (close < open_).astype(float)

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "avg_range": avg_range,
            "range_ratio": range_ratio,
            "recovery_level": recovery_level,
            "down_bar": down_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_mult, range_window, recovery_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    bar_range = high - low
    avg_range = bar_range.shift(1).rolling(window=range_window, min_periods=range_window).mean()

    range_ratio = bar_range / avg_range
    denom = bar_range.replace(0.0, np.nan)
    recovery_level = (close - low) / denom
    down_bar = close < open_

    wide_range = range_ratio > range_mult
    recovered = recovery_level > recovery_frac

    raw_entry = wide_range & down_bar & recovered
    raw_entry = raw_entry.fillna(False)

    entries = raw_entry.shift(1, fill_value=False)
    entry_bar_high = high.shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    ref_high = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    entry_high_arr = entry_bar_high.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_arr[i] > ref_high or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                ref_high = np.nan
            continue

        if entries_arr[i]:
            in_position = True
            bars_held = 0
            ref_high = entry_high_arr[i]

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits