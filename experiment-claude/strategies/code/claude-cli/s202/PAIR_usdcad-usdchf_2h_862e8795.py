import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "disp_min": (0.8, 1.5, "float"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, disp_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    ratio_mean = ratio.rolling(lookback).mean()
    ratio_std = ratio.rolling(lookback).std()
    z = (ratio - ratio_mean) / ratio_std

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    disp_a = ret_a.rolling(lookback).std()
    disp_b = ret_b.rolling(lookback).std()

    disp_a_med = disp_a.rolling(250, min_periods=1).median()
    disp_b_med = disp_b.rolling(250, min_periods=1).median()

    disp_a_ratio = disp_a / disp_a_med
    disp_b_ratio = disp_b / disp_b_med

    both_dispersed = (disp_a_ratio > disp_min) & (disp_b_ratio > disp_min)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["ratio_mean"] = ratio_mean
    out["ratio_std"] = ratio_std
    out["z"] = z
    out["disp_a"] = disp_a
    out["disp_b"] = disp_b
    out["disp_a_ratio"] = disp_a_ratio
    out["disp_b_ratio"] = disp_b_ratio
    out["both_dispersed"] = both_dispersed

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, disp_min):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, disp_min)

    z = ind["z"]
    both_dispersed = ind["both_dispersed"]

    valid = z.notna() & both_dispersed

    raw_long_entry = valid & (z < -z_entry)
    raw_short_entry = valid & (z > z_entry)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    for i in range(n):
        zi = z_vals[i]
        z_ok = not np.isnan(zi)

        if position == 0:
            if raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            should_exit = (z_ok and abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if should_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            should_exit = (z_ok and abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if should_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short