import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "atr_mult": (0.5, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, atr_mult, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    spread = log_a - log_b

    mean = spread.rolling(lookback).mean()
    std = spread.rolling(lookback).std()
    z = (spread - mean) / std.replace(0, np.nan)

    prev_close_a = a["close"].shift(1)
    tr_a = pd.concat(
        [
            a["high"] - a["low"],
            (a["high"] - prev_close_a).abs(),
            (a["low"] - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_a = tr_a.rolling(24).mean()

    range_expansion = tr_a > (atr_mult * atr_a)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["tr_a"] = tr_a
    out["atr_a"] = atr_a
    out["range_expansion"] = range_expansion

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, atr_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, atr_mult, hold_max)
    idx = ind.index

    z = ind["z"]
    expansion = ind["range_expansion"].fillna(False)

    valid = z.notna()

    raw_long_entry = (z < -entry_z) & expansion & valid
    raw_short_entry = (z > entry_z) & expansion & valid

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    valid_vals = valid.values

    for i in range(len(idx)):
        zi = z_vals[i]
        can_exit = valid_vals[i] and not math.isnan(zi) and abs(zi) < exit_z

        if position == 1:
            bars_in_pos += 1
            if can_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if can_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short