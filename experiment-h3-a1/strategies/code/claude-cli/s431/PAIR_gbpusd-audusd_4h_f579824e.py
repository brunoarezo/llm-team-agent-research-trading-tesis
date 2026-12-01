import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 240, "int"),
    "z_entry": (1.5, 2.5, "float"),
    "z_exit": (0.0, 0.5, "float"),
    "max_hold": (12, 90, "int"),
}


def _zscore(df_a, df_b, lookback):
    norm_a = df_a["close"] / df_a["close"].iloc[0]
    norm_b = df_b["close"] / df_b["close"].iloc[0]
    log_spread = np.log(norm_a) - np.log(norm_b)
    mean = log_spread.rolling(lookback, min_periods=lookback).mean()
    std = log_spread.rolling(lookback, min_periods=lookback).std()
    z = (log_spread - mean) / std.replace(0.0, np.nan)
    return log_spread, mean, std, z


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    log_spread, mean, std, z = _zscore(df_a, df_b, lookback)
    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    _, _, _, z = _zscore(df_a, df_b, lookback)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) <= z_exit or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) <= z_exit or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short