import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "max_hold": (5, 120, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ref_a = close_a.shift(lookback)
    ref_b = close_b.shift(lookback)

    ret_a = close_a / ref_a - 1.0
    ret_b = close_b / ref_b - 1.0

    spread = ret_a - ret_b

    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold)
    z = ind["zscore"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_position = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if abs(zi) <= exit_z or bars_in_position >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(zi) <= exit_z or bars_in_position >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short