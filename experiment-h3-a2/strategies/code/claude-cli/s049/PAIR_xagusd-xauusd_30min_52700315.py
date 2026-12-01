import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 20, "int"),
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (4, 96, "int"),
}


def indicators(df_a, df_b, k, lookback, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(k)
    r_b = log_b - log_b.shift(k)

    d = r_b - r_a

    mean_d = d.rolling(lookback).mean()
    std_d = d.rolling(lookback).std()

    z = (d - mean_d) / std_d
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z

    return out


def generate_signals(df_a, df_b, k, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, k, lookback, entry_z, exit_z, hold_max)
    z = ind["z"]

    n = len(z)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position == 1:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short