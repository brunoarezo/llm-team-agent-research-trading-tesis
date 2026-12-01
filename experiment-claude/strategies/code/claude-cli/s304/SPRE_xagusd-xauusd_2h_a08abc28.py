import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_lookback": (30, 150, "int"),
}


def _ratio_z(df_a, df_b, ma_n):
    log_ratio = np.log(df_b["close"]) - np.log(df_a["close"])
    mean = log_ratio.rolling(ma_n, min_periods=ma_n).mean()
    dev = log_ratio - mean
    std = dev.rolling(ma_n, min_periods=ma_n).std()
    z = dev / std.replace(0.0, np.nan)
    return log_ratio, mean, dev, std, z


def indicators(df_a, df_b, ma_n, z_entry, z_exit, hold_max, vol_lookback):
    log_ratio, mean, dev, std, z = _ratio_z(df_a, df_b, ma_n)

    vol_med = df_b["volume"].rolling(vol_lookback, min_periods=vol_lookback).median()
    activity_ok = df_b["volume"] > vol_med

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["dev"] = dev
    out["std"] = std
    out["z"] = z
    out["volume_b"] = df_b["volume"]
    out["volume_b_median"] = vol_med
    out["activity_ok"] = activity_ok
    return out


def generate_signals(df_a, df_b, ma_n, z_entry, z_exit, hold_max, vol_lookback):
    ind = indicators(df_a, df_b, ma_n, z_entry, z_exit, hold_max, vol_lookback)
    z = ind["z"]
    activity_ok = ind["activity_ok"].fillna(False)

    valid = z.notna()

    long_entry_raw = valid & activity_ok & (z < -z_entry)
    short_entry_raw = valid & activity_ok & (z > z_entry)

    exit_raw = valid & (z.abs() < z_exit)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    long_entry_arr = long_entry_raw.to_numpy()
    short_entry_arr = short_entry_raw.to_numpy()
    exit_arr = exit_raw.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if long_entry_arr[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif short_entry_arr[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short