import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_window_mult": (2, 8, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, vol_window_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean = spread.rolling(window=z_window, min_periods=z_window).mean().shift(1)
    std = spread.rolling(window=z_window, min_periods=z_window).std().shift(1)

    spread_prev = spread.shift(1)
    z = (spread_prev - mean) / std

    vol_window = int(z_window * vol_window_mult)
    std_median = std.rolling(window=vol_window, min_periods=vol_window).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["std_median"] = std_median

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, vol_window_mult, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, vol_window_mult, hold_max)

    z = ind["z"]
    std = ind["std"]
    std_median = ind["std_median"]

    vol_ok = std > std_median

    cheap = (z < -z_entry) & vol_ok
    expensive = (z > z_entry) & vol_ok

    n = len(df_a)
    index = df_a.index

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short