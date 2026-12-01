import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "vol_floor": (0.3, 1.0, "float"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_floor):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    m = s.rolling(z_win).mean()
    sd = s.rolling(z_win).std()
    z = (s - m) / sd

    sd_med = sd.rolling(500, min_periods=1).median()
    dispersion_ok = sd >= (vol_floor * sd_med)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["spread_mean"] = m
    out["spread_std"] = sd
    out["zscore"] = z
    out["sd_median_500"] = sd_med
    out["dispersion_ok"] = dispersion_ok
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_floor):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_floor)
    idx = ind.index
    z = ind["zscore"]
    disp_ok = ind["dispersion_ok"]

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    disp_vals = disp_ok.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]
        disp = disp_vals[i]

        if np.isnan(zv):
            continue

        if position == 0:
            if disp and zv <= -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif disp and zv >= z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zv) <= z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zv) <= z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short