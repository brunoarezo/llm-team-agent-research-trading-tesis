import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_bars": (5, 60, "int"),
}


def indicators(df_a, df_b, z_win, entry_z, exit_z, max_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(window=z_win, min_periods=z_win).mean()
    std = spread.rolling(window=z_win, min_periods=z_win).std()

    z = (spread - mean) / std.replace(0, np.nan)
    z_prev = z.shift(1)
    z_abs = z.abs()
    z_abs_prev = z_prev.abs()

    reverting = z_abs < z_abs_prev

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["zscore_prev"] = z_prev
    out["reverting"] = reverting
    return out


def generate_signals(df_a, df_b, z_win, entry_z, exit_z, max_bars):
    ind = indicators(df_a, df_b, z_win, entry_z, exit_z, max_bars)
    z = ind["zscore"]
    reverting = ind["reverting"].fillna(False)

    valid = z.notna() & ind["zscore_prev"].notna()

    long_entry_raw = valid & (z < -entry_z) & reverting
    short_entry_raw = valid & (z > entry_z) & reverting

    long_exit_raw = valid & (z.abs() < exit_z)
    short_exit_raw = valid & (z.abs() < exit_z)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    long_entry_arr = long_entry_raw.to_numpy()
    short_entry_arr = short_entry_raw.to_numpy()
    long_exit_arr = long_exit_raw.to_numpy()
    short_exit_arr = short_exit_raw.to_numpy()

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if long_entry_arr[i]:
                entries_long_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_arr[i]:
                entries_short_arr[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if long_exit_arr[i] or bars_in_pos >= max_bars:
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if short_exit_arr[i] or bars_in_pos >= max_bars:
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=df_a.index)
    exits_long = pd.Series(exits_long_arr, index=df_a.index)
    entries_short = pd.Series(entries_short_arr, index=df_a.index)
    exits_short = pd.Series(exits_short_arr, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short