import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "vol_max": (0.5, 0.95, "float"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ratio = np.log(close_a) - np.log(close_b)
    ratio_mean = ratio.rolling(z_win).mean()
    ratio_std = ratio.rolling(z_win).std()

    z = (ratio - ratio_mean) / ratio_std
    z = z.shift(1)

    ratio_std_shifted = ratio_std.shift(1)
    vol_thresh = ratio_std_shifted.rolling(z_win).quantile(vol_max)
    vol_ok = ratio_std_shifted <= vol_thresh

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["ratio_mean"] = ratio_mean
    out["ratio_std"] = ratio_std
    out["z"] = z
    out["vol_thresh"] = vol_thresh
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    idx = ind.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    vol_vals = vol_ok.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if vi and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) <= z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) <= z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short