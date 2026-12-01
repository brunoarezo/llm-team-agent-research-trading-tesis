import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "asym_mult": (1.2, 4.0, "float"),
    "asym_lookback": (1, 6, "int"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, z_win, z_in, asym_mult, asym_lookback, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std(ddof=0)

    zscore = (log_ratio - mean) / std.replace(0, np.nan)

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    abs_move_a = ret_a.abs().rolling(window=asym_lookback, min_periods=asym_lookback).sum()
    abs_move_b = ret_b.abs().rolling(window=asym_lookback, min_periods=asym_lookback).sum()

    eps = 1e-12
    ratio_ab = abs_move_a / (abs_move_b + eps)
    ratio_ba = abs_move_b / (abs_move_a + eps)

    asym_a_moved = ratio_ab >= asym_mult
    asym_b_moved = ratio_ba >= asym_mult

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["abs_move_a"] = abs_move_a
    out["abs_move_b"] = abs_move_b
    out["ratio_ab"] = ratio_ab
    out["ratio_ba"] = ratio_ba
    out["asym_a_moved"] = asym_a_moved
    out["asym_b_moved"] = asym_b_moved

    return out


def generate_signals(df_a, df_b, z_win, z_in, asym_mult, asym_lookback, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, asym_mult, asym_lookback, hold_max)
    zscore = ind["zscore"]
    asym_a_moved = ind["asym_a_moved"]
    asym_b_moved = ind["asym_b_moved"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = zscore.notna() & asym_a_moved.notna() & asym_b_moved.notna()

    # Spread cheap (long candidate): z below -z_in AND asymmetric move
    # (either leg moved much more than the other) drove the dislocation.
    raw_long = valid & (zscore < -z_in) & (asym_a_moved | asym_b_moved)

    # Spread expensive (short candidate): symmetric condition on the other side.
    raw_short = valid & (zscore > z_in) & (asym_a_moved | asym_b_moved)

    zscore_vals = zscore.values
    raw_long_vals = raw_long.values
    raw_short_vals = raw_short.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z = zscore_vals[i]
        z_is_nan = math.isnan(z) if z is not None else True

        if position == 1:
            bars_in_pos += 1
            if not z_is_nan and z >= 0:
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
            elif bars_in_pos >= hold_max:
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if not z_is_nan and z <= 0:
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0
            elif bars_in_pos >= hold_max:
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_long_vals[i] and not raw_short_vals[i]:
                entries_long_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i] and not raw_long_vals[i]:
                entries_short_arr[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=idx)
    exits_long = pd.Series(exits_long_arr, index=idx)
    entries_short = pd.Series(entries_short_arr, index=idx)
    exits_short = pd.Series(exits_short_arr, index=idx)

    return entries_long, exits_long, entries_short, exits_short