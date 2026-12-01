import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_lookback": (30, 300, "int"),
    "z_entry": (0.5, 3.5, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold_bars": (10, 150, "int"),
}


def _zscore(df_a, df_b, z_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    mean = spread.rolling(window=z_lookback, min_periods=z_lookback).mean()
    std = spread.rolling(window=z_lookback, min_periods=z_lookback).std()
    z = (spread - mean) / std.replace(0.0, np.nan)
    return spread, mean, std, z


def indicators(df_a, df_b, z_lookback, z_entry, z_exit, max_hold_bars):
    spread, mean, std, z = _zscore(df_a, df_b, z_lookback)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, z_lookback, z_entry, z_exit, max_hold_bars):
    _, _, _, z = _zscore(df_a, df_b, z_lookback)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_position = 0

    z_vals = z.values

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            continue

        if position == 0:
            if zv < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zv > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0
        else:
            bars_in_position += 1
            if position == 1:
                if abs(zv) <= z_exit or bars_in_position >= max_hold_bars:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_position = 0
            elif position == -1:
                if abs(zv) <= z_exit or bars_in_position >= max_hold_bars:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short