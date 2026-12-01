import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (10, 60, "int"),
    "range_mult": (1.3, 3.5, "float"),
    "close_pos": (0.15, 0.45, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, atr_window, range_mult, close_pos, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    true_range = high - low
    avg_true_range = true_range.rolling(window=atr_window, min_periods=atr_window).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    bar_return = (close - open_) / open_

    range_ratio = true_range / avg_true_range

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["avg_true_range"] = avg_true_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    out["bar_midpoint"] = (high + low) / 2.0
    return out


def generate_signals(df, atr_window, range_mult, close_pos, hold_max):
    ind = indicators(df, atr_window, range_mult, close_pos, hold_max)

    extreme_range = ind["range_ratio"] > range_mult
    weak_close = ind["close_position"] < close_pos
    negative_return = ind["bar_return"] < 0

    raw_entry = extreme_range & weak_close & negative_return & ind["range_ratio"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    midpoint = ind["bar_midpoint"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    bars_held = 0
    target_mid = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            if close[i] >= target_mid or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                target_mid = np.nan
                bars_held = 0
            continue

        if raw_entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            target_mid = midpoint[i]

    return entries, exits