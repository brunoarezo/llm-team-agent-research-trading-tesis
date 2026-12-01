import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "ret_min": (0.0005, 0.02, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, ret_min, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    ema = spread.ewm(span=lookback, min_periods=lookback, adjust=False).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - ema) / std

    ret_abs = spread.diff().abs()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["ema"] = ema
    out["std"] = std
    out["z"] = z
    out["ret_abs"] = ret_abs
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, ret_min, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, ret_min, hold_max)
    z = ind["z"]
    ret_abs = ind["ret_abs"]

    valid = z.notna() & ret_abs.notna()
    shock = ret_abs > ret_min

    raw_long_entry = valid & shock & (z < -z_entry)
    raw_short_entry = valid & shock & (z > z_entry)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]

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
            do_exit = False
            if valid_vals[i] and abs(zi) < z_exit:
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            do_exit = False
            if valid_vals[i] and abs(zi) < z_exit:
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short