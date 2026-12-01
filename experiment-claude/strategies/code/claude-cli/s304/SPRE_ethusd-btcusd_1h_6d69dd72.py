import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_win": (10, 100, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, vol_win, hold_max):
    # df_a = ethusd, df_b = btcusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    mean_r = r.rolling(z_win, min_periods=z_win).mean()
    std_r = r.rolling(z_win, min_periods=z_win).std()
    z = (r - mean_r) / std_r

    ret_b = np.log(close_b) - np.log(close_b.shift(1))
    vol_b = ret_b.rolling(vol_win, min_periods=vol_win).std()
    vol_median = vol_b.rolling(500, min_periods=vol_win).median()
    stress = vol_b > vol_median

    out = pd.DataFrame({
        "r": r,
        "mean_r": mean_r,
        "std_r": std_r,
        "z": z,
        "vol_b": vol_b,
        "vol_median": vol_median,
        "stress": stress,
    }, index=df_a.index)

    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, vol_win, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, vol_win, hold_max)
    z = ind["z"]
    stress = ind["stress"].fillna(False)

    valid = z.notna()

    long_entry_raw = valid & stress & (z < -z_entry)
    short_entry_raw = valid & stress & (z > z_entry)
    exit_raw = valid & (z.abs() < z_exit)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    stress_vals = stress.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if stress_vals[i] and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif stress_vals[i] and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = (abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short