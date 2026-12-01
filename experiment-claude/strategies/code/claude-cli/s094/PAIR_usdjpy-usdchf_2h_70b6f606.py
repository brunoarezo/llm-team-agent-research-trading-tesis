import pandas as pd
import numpy as np

PARAM_SPACE = {
    "norm_n": (30, 150, "int"),
    "z_n": (20, 120, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_z(df_a, df_b, norm_n, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    norm_a = log_a / log_a.rolling(norm_n).mean()
    norm_b = log_b / log_b.rolling(norm_n).mean()

    spread = norm_a - norm_b
    mean = spread.rolling(z_n).mean()
    std = spread.rolling(z_n).std()
    z = (spread - mean) / std.replace(0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, norm_n, z_n, z_entry, z_exit, hold_max):
    spread, mean, std, z = _spread_z(df_a, df_b, norm_n, z_n)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = np.log(df_a["close"])
    out["log_b"] = np.log(df_b["close"])
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, norm_n, z_n, z_entry, z_exit, hold_max):
    _, _, _, z = _spread_z(df_a, df_b, norm_n, z_n)

    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            if position == 1:
                exits_long.iloc[i] = True
            elif position == -1:
                exits_short.iloc[i] = True
            position = 0
            bars_in_pos = 0
            continue

        if position == 0:
            if zv < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zv > -z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zv < z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short