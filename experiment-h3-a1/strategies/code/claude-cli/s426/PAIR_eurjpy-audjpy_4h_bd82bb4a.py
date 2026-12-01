import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (30, 300, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold_bars": (10, 100, "int"),
}


def _aligned_log_ratio(df_a, df_b):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]
    log_ratio = np.log(close_a) - np.log(close_b)
    return log_ratio.sort_index()


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars):
    log_ratio = _aligned_log_ratio(df_a, df_b)

    mean = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    std = log_ratio.rolling(window=lookback, min_periods=lookback).std()

    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean": mean,
            "std": std,
            "zscore": zscore,
        }
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars)
    zscore = ind["zscore"]

    idx = zscore.index
    n = len(idx)

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = zscore.values
    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_position = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            bars_in_position = bars_in_position + 1 if position != 0 else 0
            continue

        if position == 0:
            if z < -z_entry:
                long_entries.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif z > z_entry:
                short_entries.iloc[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if z >= -z_exit or bars_in_position >= max_hold_bars:
                long_exits.iloc[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if z <= z_exit or bars_in_position >= max_hold_bars:
                short_exits.iloc[i] = True
                position = 0
                bars_in_position = 0

    return long_entries, long_exits, short_entries, short_exits