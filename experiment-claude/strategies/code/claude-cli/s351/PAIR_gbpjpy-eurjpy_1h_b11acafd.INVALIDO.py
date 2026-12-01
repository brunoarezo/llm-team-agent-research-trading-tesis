import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "vol_window": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (24, 500, "int"),
}


def _compute_z(df_a, df_b, z_window, vol_window):
    # df_a = gbpjpy, df_b = eurjpy
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    d = s.diff()

    mean_s = s.rolling(window=z_window, min_periods=z_window).mean()
    std_d = d.rolling(window=vol_window, min_periods=vol_window).std()

    denom = std_d * math.sqrt(z_window)
    denom = denom.replace(0.0, np.nan)

    z = (s - mean_s) / denom

    out = pd.DataFrame(
        {
            "s": s,
            "mean_s": mean_s,
            "std_d": std_d,
            "z": z,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, z_window, vol_window, z_entry, z_exit, hold_max):
    return _compute_z(df_a, df_b, z_window, vol_window)


def generate_signals(df_a, df_b, z_window, vol_window, z_entry, z_exit, hold_max):
    ind = _compute_z(df_a, df_b, z_window, vol_window)
    idx = ind.index

    # Use only information available BEFORE the current bar: shift z by one bar.
    z = ind["z"].shift(1)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    state = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    z_vals = z.values
    n = len(idx)

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                state = 1
                bars_held = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                state = -1
                bars_held = 0
        elif state == 1:
            bars_held += 1
            if abs(zi) < z_exit or bars_held >= hold_max:
                exits_long.iloc[i] = True
                state = 0
                bars_held = 0
        elif state == -1:
            bars_held += 1
            if abs(zi) < z_exit or bars_held >= hold_max:
                exits_short.iloc[i] = True
                state = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short