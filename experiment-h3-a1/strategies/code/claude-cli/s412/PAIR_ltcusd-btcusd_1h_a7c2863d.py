import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (60, 900, "int"),
    "z_entry": (1.5, 3.5, "float"),
    "z_exit": (0.0, 0.75, "float"),
    "vol_floor_q": (0.1, 0.6, "float"),
    "hold_max": (12, 120, "int"),
}


def _common_log_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    lr = np.log(close_a) - np.log(close_b)
    return lr, idx


def indicators(df_a, df_b, z_win, z_entry, z_exit, vol_floor_q, hold_max):
    lr, idx = _common_log_ratio(df_a, df_b)

    lr_mean = lr.rolling(z_win).mean()
    lr_std = lr.rolling(z_win).std()
    z_raw = (lr - lr_mean) / lr_std.replace(0, np.nan)
    z = z_raw.shift(1)

    spread_vol = lr.diff().rolling(24).std()
    vol_floor = spread_vol.rolling(z_win).quantile(vol_floor_q)
    vol_floor_shifted = vol_floor.shift(1)
    spread_vol_shifted = spread_vol.shift(1)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = lr
    out["lr_mean"] = lr_mean
    out["lr_std"] = lr_std
    out["z"] = z
    out["spread_vol"] = spread_vol_shifted
    out["vol_floor"] = vol_floor_shifted
    out["vol_ok"] = spread_vol_shifted >= vol_floor_shifted
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, vol_floor_q, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, vol_floor_q, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = z.notna()

    cheap = (z <= -z_entry) & vol_ok & valid
    expensive = (z >= z_entry) & vol_ok & valid

    entries_long = cheap & ~expensive
    entries_short = expensive & ~cheap

    exit_cond = (z.abs() <= z_exit) & valid

    n = len(z)
    exits_long = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    in_long = False
    in_short = False
    bars_since_entry = 0

    z_vals = z.values
    exit_vals = exit_cond.values
    entries_long_vals = entries_long.values
    entries_short_vals = entries_short.values
    exits_long_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_long:
            bars_since_entry += 1
            if exit_vals[i] or bars_since_entry >= hold_max:
                exits_long_arr[i] = True
                in_long = False
                bars_since_entry = 0
        elif in_short:
            bars_since_entry += 1
            if exit_vals[i] or bars_since_entry >= hold_max:
                exits_short_arr[i] = True
                in_short = False
                bars_since_entry = 0

        if not in_long and not in_short:
            if entries_long_vals[i]:
                in_long = True
                bars_since_entry = 0
            elif entries_short_vals[i]:
                in_short = True
                bars_since_entry = 0

    exits_long = pd.Series(exits_long_arr, index=z.index)
    exits_short = pd.Series(exits_short_arr, index=z.index)

    return entries_long, exits_long, entries_short, exits_short