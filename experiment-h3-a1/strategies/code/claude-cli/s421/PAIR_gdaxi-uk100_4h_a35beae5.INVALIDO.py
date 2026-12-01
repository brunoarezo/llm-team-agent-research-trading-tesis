import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (40, 120, "int"),
    "vol_window": (40, 120, "int"),
    "z_entry": (1.5, 2.5, "float"),
    "z_exit": (0.0, 0.6, "float"),
    "hold_max": (12, 30, "int"),
}


def _compute_z(df_a, df_b, z_window, vol_window):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    ratio = np.log(close_a) - np.log(close_b)
    diff = ratio.diff()

    vol = diff.rolling(vol_window, min_periods=vol_window).std()
    vol_shifted = vol.shift(1)

    mean_ratio = ratio.rolling(z_window, min_periods=z_window).mean()
    mean_ratio_shifted = mean_ratio.shift(1)
    ratio_shifted = ratio.shift(1)

    denom = vol_shifted * np.sqrt(z_window)
    z = (ratio_shifted - mean_ratio_shifted) / denom
    z = z.replace([np.inf, -np.inf], np.nan)

    return ratio, mean_ratio, vol, z


def indicators(df_a, df_b, z_window, vol_window, z_entry, z_exit, hold_max):
    ratio, mean_ratio, vol, z = _compute_z(df_a, df_b, z_window, vol_window)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["mean_ratio"] = mean_ratio
    out["vol"] = vol
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_window, vol_window, z_entry, z_exit, hold_max):
    ratio, mean_ratio, vol, z = _compute_z(df_a, df_b, z_window, vol_window)
    n = len(z)
    idx = z.index

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            if position == 1:
                bars_held += 1
            elif position == -1:
                bars_held += 1
            continue

        if position == 0:
            if zi <= -z_entry:
                long_entries.iloc[i] = True
                position = 1
                bars_held = 0
            elif zi >= z_entry:
                short_entries.iloc[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if abs(zi) <= z_exit or bars_held >= hold_max:
                long_exits.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(zi) <= z_exit or bars_held >= hold_max:
                short_exits.iloc[i] = True
                position = 0
                bars_held = 0

    return long_entries, long_exits, short_entries, short_exits