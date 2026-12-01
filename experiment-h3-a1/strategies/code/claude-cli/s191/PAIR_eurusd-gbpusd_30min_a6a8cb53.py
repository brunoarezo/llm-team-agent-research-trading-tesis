import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "max_hold": (2, 48, "int"),
    "vol_lookback_mult": (2, 8, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold, vol_lookback_mult):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a - log_b
    m = s.rolling(window=lookback, min_periods=lookback).mean()
    sd = s.rolling(window=lookback, min_periods=lookback).std()

    z = (s - m) / sd

    vol_window = int(lookback * vol_lookback_mult)
    sd_median = sd.rolling(window=vol_window, min_periods=vol_window).median()
    vol_ok = sd > sd_median

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["m"] = m
    out["sd"] = sd
    out["z"] = z
    out["sd_median"] = sd_median
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold, vol_lookback_mult):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold, vol_lookback_mult)

    z = ind["z"]
    vol_ok = ind["vol_ok"]
    n = len(df_a)

    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    valid = z.notna() & vol_ok.notna()

    raw_long_entry = valid & vol_ok & (z < -z_entry)
    raw_short_entry = valid & vol_ok & (z > z_entry)
    raw_exit = z.notna() & (z.abs() < z_exit)

    z_vals = z.values
    exit_vals = raw_exit.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if long_entry_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= max_hold:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= max_hold:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short