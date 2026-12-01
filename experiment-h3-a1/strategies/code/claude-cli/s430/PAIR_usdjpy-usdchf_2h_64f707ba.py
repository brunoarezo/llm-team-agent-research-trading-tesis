import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (40, 260, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 1.0, "float"),
    "hold_max": (12, 120, "int"),
}


def _zscore(df_a, df_b, lookback):
    spread = np.log(df_a["close"] / df_b["close"])
    mean = spread.rolling(lookback).mean()
    std = spread.rolling(lookback).std()
    z = (spread - mean) / std.replace(0, np.nan)
    return spread, mean, std, z


def indicators(df_a, df_b, lookback, z_in, z_out, hold_max):
    spread, mean, std, z = _zscore(df_a, df_b, lookback)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_in, z_out, hold_max):
    spread, mean, std, z = _zscore(df_a, df_b, lookback)
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.values
    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short