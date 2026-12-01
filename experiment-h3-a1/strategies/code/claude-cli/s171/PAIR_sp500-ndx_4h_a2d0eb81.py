import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "norm_n": (10, 80, "int"),
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, norm_n, lookback, z_entry, hold_max):
    norm_n = int(norm_n)
    lookback = int(lookback)
    hold_max = int(hold_max)

    close_a = df_a["close"]
    close_b = df_b["close"]

    mean_a = close_a.rolling(norm_n).mean()
    mean_b = close_b.rolling(norm_n).mean()

    norm_a = close_a / mean_a
    norm_b = close_b / mean_b

    spread = norm_a - norm_b

    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()

    z = (spread - spread_mean) / spread_std

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, norm_n, lookback, z_entry, hold_max):
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, norm_n, lookback, z_entry, hold_max)
    z = ind["z"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= 0.0 or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= 0.0 or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short