import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (6, 60, "int"),
}


def _ratio_zscore(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ratio = log_a - log_b
    mean = ratio.rolling(window=lookback, min_periods=lookback).mean()
    std = ratio.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z = (ratio - mean) / std.replace(0.0, np.nan)
    return ratio, mean, std, z


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    ratio, mean, std, z = _ratio_zscore(df_a, df_b, lookback)
    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["ratio_mean"] = mean
    out["ratio_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    _, _, _, z = _ratio_zscore(df_a, df_b, lookback)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short