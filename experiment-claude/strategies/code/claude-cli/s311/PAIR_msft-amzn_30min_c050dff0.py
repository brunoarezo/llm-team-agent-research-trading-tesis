import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, vol_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(z_win, min_periods=z_win).std()
    zscore = (log_ratio - mean) / std.replace(0, np.nan)

    ret = log_ratio.diff()
    realized_vol = ret.rolling(z_win, min_periods=z_win).std()
    vol_median_ref = realized_vol.rolling(250, min_periods=250).median()
    vol_ratio = realized_vol / vol_median_ref.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_median_ref"] = vol_median_ref
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, vol_cap, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, vol_cap, hold_max)
    zscore = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    valid = zscore.notna() & vol_ratio.notna()
    vol_ok = vol_ratio <= vol_cap

    cheap = valid & vol_ok & (zscore < -z_entry)
    expensive = valid & vol_ok & (zscore > z_entry)

    exit_zone = valid & (zscore.abs() <= z_exit)

    n = len(zscore)
    long_entries = pd.Series(False, index=zscore.index)
    long_exits = pd.Series(False, index=zscore.index)
    short_entries = pd.Series(False, index=zscore.index)
    short_exits = pd.Series(False, index=zscore.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = zscore.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    exit_vals = exit_zone.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if cheap_vals[i]:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits