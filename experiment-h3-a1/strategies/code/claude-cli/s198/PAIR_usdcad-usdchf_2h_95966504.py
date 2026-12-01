import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)
    mean = log_ratio.rolling(lookback).mean()
    std = log_ratio.rolling(lookback).std()
    z = (log_ratio - mean) / std

    extreme_window = lookback * 2
    roll_max = log_ratio.rolling(extreme_window).max()
    roll_min = log_ratio.rolling(extreme_window).min()
    at_extreme = (log_ratio >= roll_max) | (log_ratio <= roll_min)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["at_extreme"] = at_extreme
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max)
    z = ind["z"]
    at_extreme = ind["at_extreme"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    extreme_vals = at_extreme.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        exi = extreme_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry and not exi:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry and not exi:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            if abs(zi) < z_exit:
                exit_now = True
            elif abs(zi) > z_stop:
                exit_now = True
            elif bars_in_pos >= hold_max:
                exit_now = True

            if exit_now:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short