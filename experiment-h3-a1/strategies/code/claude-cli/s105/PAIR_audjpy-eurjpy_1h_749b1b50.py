import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_ratio_min": (0.6, 1.4, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, z_window, entry_z, exit_z, vol_ratio_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()

    long_window = 4 * z_window
    std_long = spread.rolling(window=long_window, min_periods=long_window).std()

    z = (spread - mean) / std

    stationary = std > (std_long * vol_ratio_min)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["std_long"] = std_long
    out["z"] = z
    out["stationary"] = stationary

    return out


def generate_signals(df_a, df_b, z_window, entry_z, exit_z, vol_ratio_min, hold_max):
    ind = indicators(df_a, df_b, z_window, entry_z, exit_z, vol_ratio_min, hold_max)

    z = ind["z"]
    stationary = ind["stationary"].fillna(False)
    z_prev = z.shift(1)

    valid = z.notna() & z_prev.notna()

    cross_down = valid & (z < -entry_z) & (z_prev >= -entry_z)
    cross_up = valid & (z > entry_z) & (z_prev <= entry_z)

    entries_long = cross_down & stationary
    entries_short = cross_up & stationary

    # Aseguramos exclusividad mutua entre entradas largo/corto
    entries_long = entries_long & ~entries_short

    n = len(z)
    exits_long = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    z_vals = z.values
    entries_long_vals = entries_long.values
    entries_short_vals = entries_short.values
    exits_long_vals = np.zeros(n, dtype=bool)
    exits_short_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        z_valid = not np.isnan(zi)

        if in_long:
            bars_in_pos += 1
            should_exit = (z_valid and abs(zi) < exit_z) or (bars_in_pos >= hold_max)
            if should_exit:
                exits_long_vals[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            should_exit = (z_valid and abs(zi) < exit_z) or (bars_in_pos >= hold_max)
            if should_exit:
                exits_short_vals[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if entries_long_vals[i]:
                in_long = True
                bars_in_pos = 0
            elif entries_short_vals[i]:
                in_short = True
                bars_in_pos = 0

    exits_long = pd.Series(exits_long_vals, index=z.index)
    exits_short = pd.Series(exits_short_vals, index=z.index)

    return entries_long, exits_long, entries_short, exits_short