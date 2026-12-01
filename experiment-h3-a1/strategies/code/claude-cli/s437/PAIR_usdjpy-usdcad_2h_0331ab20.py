import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (30, 300, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (10, 150, "int"),
    "stop_z": (1.0, 4.0, "float"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold, stop_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["z_prev"] = z.shift(1)

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold, stop_z):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold, stop_z)
    z = ind["z"]
    z_prev = ind["z_prev"]

    idx = z.index
    n = len(idx)

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z.values
    z_prev_vals = z_prev.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zpi = z_prev_vals[i]

        if np.isnan(zi) or np.isnan(zpi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            # spread cheap: buy spread (z below -entry, with prior bar more extreme)
            if zi <= -z_entry and zpi > zi:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_entry and zpi < zi:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            if abs(zi) <= z_exit:
                exit_now = True
            elif bars_in_pos >= max_hold:
                exit_now = True
            elif abs(zi) >= (z_entry + stop_z):
                exit_now = True

            if exit_now:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits