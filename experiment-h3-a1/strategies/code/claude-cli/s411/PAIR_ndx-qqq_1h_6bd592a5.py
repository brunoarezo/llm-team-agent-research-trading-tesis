import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (8, 120, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 0.75, "float"),
    "vol_min": (0.0, 0.002, "float"),
    "hold_max": (3, 25, "int"),
}


def _spread_and_z(df_a, df_b, n_z):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    mean = s.rolling(window=n_z, min_periods=n_z).mean()
    std = s.rolling(window=n_z, min_periods=n_z).std()
    z = (s - mean) / std.replace(0.0, np.nan)

    return common_idx, s, mean, std, z


def indicators(df_a, df_b, n_z, z_in, z_out, vol_min, hold_max):
    common_idx, s, mean, std, z = _spread_and_z(df_a, df_b, n_z)

    out = pd.DataFrame(index=common_idx)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    out["vol_ok"] = std >= vol_min
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, vol_min, hold_max):
    common_idx, s, mean, std, z = _spread_and_z(df_a, df_b, n_z)

    n = len(common_idx)
    entries_long = pd.Series(False, index=common_idx)
    exits_long = pd.Series(False, index=common_idx)
    entries_short = pd.Series(False, index=common_idx)
    exits_short = pd.Series(False, index=common_idx)

    z_vals = z.to_numpy()
    std_vals = std.to_numpy()

    state = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        stdi = std_vals[i]

        if np.isnan(zi) or np.isnan(stdi):
            if state != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if state == 1:
                        exits_long.iloc[i] = True
                    else:
                        exits_short.iloc[i] = True
                    state = 0
                    bars_in_pos = 0
            continue

        vol_ok = stdi >= vol_min

        if state == 0:
            if vol_ok and zi < -z_in:
                entries_long.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif vol_ok and zi > z_in:
                entries_short.iloc[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short