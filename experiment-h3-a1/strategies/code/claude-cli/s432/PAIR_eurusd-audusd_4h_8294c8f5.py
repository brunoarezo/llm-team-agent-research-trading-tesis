import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (30, 250, "int"),
    "entry_z": (0.75, 2.5, "float"),
    "exit_z": (0.0, 0.75, "float"),
    "max_hold_bars": (10, 80, "int"),
}


def _zscore(df_a, df_b, lookback):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    mean = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    std = log_ratio.rolling(window=lookback, min_periods=lookback).std()
    z = (log_ratio - mean) / std.replace(0.0, np.nan)
    return log_ratio, mean, std, z


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold_bars):
    log_ratio, mean, std, z = _zscore(df_a, df_b, lookback)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold_bars):
    _, _, _, z = _zscore(df_a, df_b, lookback)
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_values = z.to_numpy()

    for i in range(n):
        zi = z_values[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi <= -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -exit_z or bars_in_pos >= max_hold_bars:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= exit_z or bars_in_pos >= max_hold_bars:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short