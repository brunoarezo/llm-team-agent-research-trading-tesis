import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_win": (60, 500, "int"),
    "z_in": (1.2, 3.5, "float"),
    "z_out": (0.1, 1.2, "float"),
    "vol_min": (0.0005, 0.02, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_win, z_in, z_out, vol_min, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    mean = spread.rolling(window=n_win, min_periods=n_win).mean()
    std = spread.rolling(window=n_win, min_periods=n_win).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_ok"] = std >= vol_min

    return out


def generate_signals(df_a, df_b, n_win, z_in, z_out, vol_min, hold_max):
    ind = indicators(df_a, df_b, n_win, z_in, z_out, vol_min, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            # sin dato valido: mantener estado, no se puede decidir
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if vi and zi <= -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and zi >= z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short