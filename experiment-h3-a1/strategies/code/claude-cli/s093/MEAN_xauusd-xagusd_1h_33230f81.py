import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "win": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _log_ret(df):
    return np.log(df["close"]).diff()


def indicators(df_a, df_b, win, entry_z, exit_z, stop_z, hold_max):
    ret_a = _log_ret(df_a)
    ret_b = _log_ret(df_b)

    diff = ret_b - ret_a  # xag - xau
    cum_res = diff.rolling(window=win, min_periods=win).sum()
    vol = diff.rolling(window=win, min_periods=win).std(ddof=0)

    z = cum_res / vol.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["cum_res"] = cum_res
    out["vol"] = vol
    out["z"] = z

    return out


def generate_signals(df_a, df_b, win, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, win, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        zi = z_vals[i]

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
            if zi >= -exit_z:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif zi <= -stop_z:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= exit_z:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif zi >= stop_z:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short