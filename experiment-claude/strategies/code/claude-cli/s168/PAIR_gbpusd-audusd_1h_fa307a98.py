import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_n": (20, 200, "int"),
    "vol_lookback": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, lookback_n, vol_lookback, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a).diff()
    log_ret_b = np.log(close_b).diff()

    cum_ret_a = log_ret_a.rolling(lookback_n).sum()
    cum_ret_b = log_ret_b.rolling(lookback_n).sum()

    spread = cum_ret_a - cum_ret_b

    spread_mean = spread.rolling(lookback_n).mean()
    spread_std = spread.rolling(lookback_n).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    vol_median = spread_std.rolling(vol_lookback).median()
    amplitude_ok = spread_std > vol_median

    out = pd.DataFrame(index=df_a.index)
    out["cum_ret_a"] = cum_ret_a
    out["cum_ret_b"] = cum_ret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["vol_median"] = vol_median
    out["amplitude_ok"] = amplitude_ok
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback_n, vol_lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback_n, vol_lookback, z_entry, z_exit, hold_max)

    zscore = ind["zscore"]
    amplitude_ok = ind["amplitude_ok"].fillna(False)

    valid = zscore.notna()

    raw_long_entry = (zscore <= -z_entry) & amplitude_ok & valid
    raw_short_entry = (zscore >= z_entry) & amplitude_ok & valid
    exit_cross = (zscore.abs() <= z_exit) & valid

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_position = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_cross.to_numpy()
    valid_arr = valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            continue

        if position == 1:
            bars_in_position += 1
            if exit_arr[i] or bars_in_position >= hold_max:
                xl[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if exit_arr[i] or bars_in_position >= hold_max:
                xs[i] = True
                position = 0
                bars_in_position = 0

        if position == 0:
            if raw_long_arr[i] and not raw_short_arr[i]:
                el[i] = True
                position = 1
                bars_in_position = 0
            elif raw_short_arr[i] and not raw_long_arr[i]:
                es[i] = True
                position = -1
                bars_in_position = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short