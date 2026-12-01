import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_bars": (20, 150, "int"),
    "entry_pct": (0.65, 0.95, "float"),
    "exit_pct": (0.25, 0.70, "float"),
    "min_hold_bars": (2, 20, "int"),
}


def indicators(df, range_bars, entry_pct, exit_pct, min_hold_bars):
    high_roll = df["high"].rolling(range_bars, min_periods=range_bars).max()
    low_roll = df["low"].rolling(range_bars, min_periods=range_bars).min()
    span = high_roll - low_roll
    span_safe = span.replace(0.0, np.nan)

    channel_pos = (df["close"] - low_roll) / span_safe
    channel_pos = channel_pos.clip(lower=0.0, upper=1.0)

    out = pd.DataFrame(index=df.index)
    out["high_roll"] = high_roll
    out["low_roll"] = low_roll
    out["span"] = span
    out["channel_pos"] = channel_pos
    return out


def generate_signals(df, range_bars, entry_pct, exit_pct, min_hold_bars):
    ind = indicators(df, range_bars, entry_pct, exit_pct, min_hold_bars)
    channel_pos = ind["channel_pos"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    pos_valid = channel_pos.notna()
    pos_vals = channel_pos.values
    valid_vals = pos_valid.values

    for i in range(n):
        if not in_position:
            if valid_vals[i] and pos_vals[i] >= entry_pct:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            if bars_since_entry >= min_hold_bars and valid_vals[i] and pos_vals[i] < exit_pct:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0

    return entries, exits