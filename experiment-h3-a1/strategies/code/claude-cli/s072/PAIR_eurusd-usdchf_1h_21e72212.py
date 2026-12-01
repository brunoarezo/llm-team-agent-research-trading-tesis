import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a + log_b

    m = s.rolling(window=z_win, min_periods=z_win).mean()
    sd = s.rolling(window=z_win, min_periods=z_win).std()

    z = (s - m) / sd

    sd_median = sd.rolling(window=500, min_periods=z_win).median()
    vol_ok = sd > sd_median

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["m"] = m
    out["sd"] = sd
    out["z"] = z
    out["sd_median"] = sd_median
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, z_stop, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna() & vol_ok.notna()

    z_vals = z.values
    vol_ok_vals = vol_ok.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            # sin datos suficientes: no se opera, se mantiene estado sin señales
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]

        if position == 0:
            if vol_ok_vals[i] and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok_vals[i] and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or zi <= -z_stop * 0 and False:
                pass
            if abs(zi) < z_exit or zi < -z_stop or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or zi > z_stop or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short