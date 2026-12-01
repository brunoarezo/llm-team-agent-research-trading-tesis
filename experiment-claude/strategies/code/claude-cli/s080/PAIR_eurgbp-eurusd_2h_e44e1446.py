import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "k": (2, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    ret_a = log_a.diff(k)
    ret_b = log_b.diff(k)
    euro_ret = (ret_a + ret_b) / 2.0
    abs_euro_ret = euro_ret.abs()
    median_abs_euro_ret = abs_euro_ret.rolling(window=lookback, min_periods=lookback).median()

    idio_dislocation = abs_euro_ret < median_abs_euro_ret

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["euro_ret"] = euro_ret
    out["abs_euro_ret"] = abs_euro_ret
    out["median_abs_euro_ret"] = median_abs_euro_ret
    out["idio_dislocation"] = idio_dislocation

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, k, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, k, hold_max)
    z = ind["z"]
    idio = ind["idio_dislocation"].fillna(False)

    valid = z.notna()

    raw_long_entry = valid & idio & (z <= -z_entry)
    raw_short_entry = valid & idio & (z >= z_entry)
    exit_signal = valid & (z.abs() <= z_exit)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    exit_vals = exit_signal.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if raw_long_vals[i] and not raw_short_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i] and not raw_long_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short