import pandas as pd
import numpy as np

PARAM_SPACE = {
    "win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_floor": (0.5, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_z(df_a, df_b, win):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a / close_a.shift(win) - 1.0
    ret_b = close_b / close_b.shift(win) - 1.0

    spread = ret_a - ret_b

    mean = spread.rolling(window=win, min_periods=win).mean()
    std = spread.rolling(window=win, min_periods=win).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, win, z_in, z_out, vol_floor, hold_max):
    spread, mean, std, z = _spread_z(df_a, df_b, win)

    std_median = std.rolling(window=250, min_periods=win).median()
    vol_ratio = std / std_median.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["std_median_250"] = std_median
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, win, z_in, z_out, vol_floor, hold_max):
    spread, mean, std, z = _spread_z(df_a, df_b, win)

    std_median = std.rolling(window=250, min_periods=win).median()
    vol_ratio = std / std_median.replace(0.0, np.nan)
    vol_ok = vol_ratio >= vol_floor

    valid = z.notna() & vol_ok

    long_entries = valid & (z <= -z_in)
    short_entries = valid & (z >= z_in)

    # Aseguramos exclusividad entre entradas largo y corto
    long_entries = long_entries & ~short_entries

    exit_by_z = z.abs() <= z_out
    exit_by_z = exit_by_z.fillna(False)

    n = len(df_a.index)
    long_exits = pd.Series(False, index=df_a.index)
    short_exits = pd.Series(False, index=df_a.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    z_vals = z.values
    exit_vals = exit_by_z.values
    long_entry_vals = long_entries.values
    short_entry_vals = short_entries.values
    long_exit_arr = np.zeros(n, dtype=bool)
    short_exit_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_long:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                long_exit_arr[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                short_exit_arr[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if long_entry_vals[i]:
                in_long = True
                bars_in_pos = 0
            elif short_entry_vals[i]:
                in_short = True
                bars_in_pos = 0

    long_exits = pd.Series(long_exit_arr, index=df_a.index)
    short_exits = pd.Series(short_exit_arr, index=df_a.index)

    return long_entries, long_exits, short_entries, short_exits