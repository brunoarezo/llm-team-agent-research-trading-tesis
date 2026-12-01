import numpy as np
import pandas as pd

PARAM_SPACE = {
    "zscore_window": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, zscore_window, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=zscore_window, min_periods=zscore_window).mean()
    std = log_ratio.rolling(window=zscore_window, min_periods=zscore_window).std()

    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, zscore_window, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, zscore_window, entry_z, exit_z, hold_max)
    zscore = ind["zscore"]

    n = len(zscore)
    entries_long = pd.Series(False, index=zscore.index)
    exits_long = pd.Series(False, index=zscore.index)
    entries_short = pd.Series(False, index=zscore.index)
    exits_short = pd.Series(False, index=zscore.index)

    z_vals = zscore.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            continue

        if position == 0:
            if z <= -entry_z:
                position = 1
                bars_in_pos = 0
                entries_long_arr[i] = True
            elif z >= entry_z:
                position = -1
                bars_in_pos = 0
                entries_short_arr[i] = True
        elif position == 1:
            bars_in_pos += 1
            if z >= -exit_z or bars_in_pos >= hold_max:
                position = 0
                bars_in_pos = 0
                exits_long_arr[i] = True
        elif position == -1:
            bars_in_pos += 1
            if z <= exit_z or bars_in_pos >= hold_max:
                position = 0
                bars_in_pos = 0
                exits_short_arr[i] = True

    entries_long[:] = entries_long_arr
    exits_long[:] = exits_long_arr
    entries_short[:] = entries_short_arr
    exits_short[:] = exits_short_arr

    return entries_long, exits_long, entries_short, exits_short