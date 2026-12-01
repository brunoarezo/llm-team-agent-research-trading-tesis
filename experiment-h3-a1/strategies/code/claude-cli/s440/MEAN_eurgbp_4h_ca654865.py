import pandas as pd
import numpy as np

PARAM_SPACE = {
    "zscore_lookback": (20, 150, "int"),
    "z_entry": (-3.0, -1.0, "float"),
    "z_exit": (-1.0, 1.0, "float"),
    "max_hold_bars": (6, 60, "int"),
}


def indicators(df, zscore_lookback, z_entry, z_exit, max_hold_bars):
    close = df["close"]
    mean = close.rolling(zscore_lookback).mean()
    std = close.rolling(zscore_lookback).std()
    zscore = (close - mean) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df, zscore_lookback, z_entry, z_exit, max_hold_bars):
    ind = indicators(df, zscore_lookback, z_entry, z_exit, max_hold_bars)
    zscore = ind["zscore"]
    zscore_prev = zscore.shift(1)

    entries = (zscore < z_entry) & (zscore_prev >= z_entry)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            z = zscore.iloc[i]
            exit_due_to_level = (not pd.isna(z)) and (z > z_exit)
            exit_due_to_time = bars_held >= max_hold_bars
            if exit_due_to_level or exit_due_to_time:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if entries.iloc[i] and not in_position:
            in_position = True
            bars_held = 0

    return entries, exits