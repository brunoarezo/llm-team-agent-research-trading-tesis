import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "win": (30, 300, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "max_hold": (10, 80, "int"),
}


def indicators(df_a, df_b, win, z_in, z_out, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(window=win, min_periods=win).mean()
    std = spread.rolling(window=win, min_periods=win).std()
    z = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, win, z_in, z_out, max_hold):
    ind = indicators(df_a, df_b, win, z_in, z_out, max_hold)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if math.isnan(zv):
            if position == 0:
                continue
            else:
                bars_in_pos += 1
                continue

        if position == 0:
            if zv <= -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv >= z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zv) <= z_out or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zv) <= z_out or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short