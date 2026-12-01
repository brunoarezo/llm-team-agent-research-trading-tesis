import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore(df_a, df_b, ventana):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()
    diff = ret_a - ret_b

    cum_diff = diff.rolling(window=ventana, min_periods=ventana).sum()
    diff_std = diff.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = cum_diff / diff_std.replace(0.0, np.nan)
    return ret_a, ret_b, diff, cum_diff, diff_std, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ret_a, ret_b, diff, cum_diff, diff_std, z = _zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ret_diff"] = diff
    out["cum_diff"] = cum_diff
    out["diff_std"] = diff_std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    _, _, _, _, _, z = _zscore(df_a, df_b, ventana)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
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
            if zi >= -exit_z or zi < -stop_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= exit_z or zi > stop_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short