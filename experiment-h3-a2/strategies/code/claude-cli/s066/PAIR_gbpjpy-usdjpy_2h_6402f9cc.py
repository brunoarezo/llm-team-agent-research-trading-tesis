import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - mean) / std

    std_median = std.rolling(lookback, min_periods=lookback).median()
    vol_ok = std > std_median

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["std_median"] = std_median
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    z_prev = z.shift(1)

    cross_below_entry = (z_prev >= -z_entry) & (z < -z_entry)
    cross_above_entry = (z_prev <= z_entry) & (z > z_entry)

    raw_long_entry = cross_below_entry & vol_ok
    raw_short_entry = cross_above_entry & vol_ok

    valid = z.notna() & z_prev.notna()
    raw_long_entry = raw_long_entry & valid
    raw_short_entry = raw_short_entry & valid

    n = len(df_a)
    long_entries = pd.Series(False, index=df_a.index)
    short_entries = pd.Series(False, index=df_a.index)
    long_exits = pd.Series(False, index=df_a.index)
    short_exits = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    for i in range(n):
        zi = z_vals[i]

        if position == 1:
            bars_in_pos += 1
            exit_cond = (not np.isnan(zi) and abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if exit_cond:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_cond = (not np.isnan(zi) and abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if exit_cond:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_long_vals[i]:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits