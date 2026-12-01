import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "disp_lookback_mult": (2, 8, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, disp_lookback_mult, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    resid = log_a - log_b
    resid_mean = resid.rolling(lookback, min_periods=lookback).mean()
    resid_std = resid.rolling(lookback, min_periods=lookback).std()

    demeaned = resid - resid_mean
    z = demeaned / resid_std.replace(0, np.nan)

    disp_window = int(lookback * disp_lookback_mult)
    disp_median = resid_std.rolling(disp_window, min_periods=disp_window).median()
    dispersion_ok = resid_std < disp_median

    out = pd.DataFrame(index=df_a.index)
    out["resid"] = resid
    out["resid_mean"] = resid_mean
    out["resid_std"] = resid_std
    out["z"] = z
    out["disp_median"] = disp_median
    out["dispersion_ok"] = dispersion_ok
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, disp_lookback_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, disp_lookback_mult, hold_max)
    z = ind["z"]
    dispersion_ok = ind["dispersion_ok"].fillna(False)

    valid = z.notna()

    raw_long_entry = (z < -z_entry) & dispersion_ok & valid
    raw_short_entry = (z > z_entry) & dispersion_ok & valid
    exit_condition = (z.abs() < z_exit) & valid

    n = len(df_a)
    long_entries = pd.Series(False, index=df_a.index)
    short_entries = pd.Series(False, index=df_a.index)
    long_exits = pd.Series(False, index=df_a.index)
    short_exits = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_condition.to_numpy()

    long_entries_arr = np.zeros(n, dtype=bool)
    short_entries_arr = np.zeros(n, dtype=bool)
    long_exits_arr = np.zeros(n, dtype=bool)
    short_exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_long_arr[i]:
                position = 1
                bars_in_trade = 0
                long_entries_arr[i] = True
            elif raw_short_arr[i]:
                position = -1
                bars_in_trade = 0
                short_entries_arr[i] = True
        elif position == 1:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                long_exits_arr[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                short_exits_arr[i] = True
                position = 0
                bars_in_trade = 0

    long_entries = pd.Series(long_entries_arr, index=df_a.index)
    long_exits = pd.Series(long_exits_arr, index=df_a.index)
    short_entries = pd.Series(short_entries_arr, index=df_a.index)
    short_exits = pd.Series(short_exits_arr, index=df_a.index)

    return long_entries, long_exits, short_entries, short_exits