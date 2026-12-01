import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (30, 400, "int"),
    "entry_z": (0.8, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "max_hold": (10, 150, "int"),
}


def indicators(df_a, df_b, z_window, entry_z, exit_z, stop_z, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()

    z = (spread - mean) / std
    z = z.where(std > 0)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_window, entry_z, exit_z, stop_z, max_hold):
    ind = indicators(df_a, df_b, z_window, entry_z, exit_z, stop_z, max_hold)
    z = ind["z"]
    std = ind["std"]
    valid = (std > 0) & z.notna()

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    z_vals = z.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            # cannot evaluate this bar; if in position, still count holding time
            if position != 0:
                bars_held += 1
            continue

        zi = z_vals[i]

        if position == 0:
            if zi <= -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif zi >= entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if abs(zi) <= exit_z:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
            elif zi <= -stop_z:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
            elif bars_held >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(zi) <= exit_z:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0
            elif zi >= stop_z:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0
            elif bars_held >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short