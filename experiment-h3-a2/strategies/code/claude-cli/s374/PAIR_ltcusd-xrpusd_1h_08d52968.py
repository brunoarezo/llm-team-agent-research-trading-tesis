import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "vol_floor": (0.3, 1.0, "float"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_floor):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(z_win, min_periods=z_win).mean()
    spread_std = spread.rolling(z_win, min_periods=z_win).std()
    z = (spread - spread_mean) / spread_std

    vol_avg = spread_std.rolling(200, min_periods=200).mean()
    vol_ok = spread_std > (vol_floor * vol_avg)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["vol_avg"] = vol_avg
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_floor):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_floor)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)
    z_stop = z_entry + 1.5

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]
        v = vol_vals[i]

        if np.isnan(zv):
            continue

        if position == 0:
            if v and zv < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif v and zv > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zv) < z_exit or bars_in_pos >= hold_max or zv < -z_stop:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zv) < z_exit or bars_in_pos >= hold_max or zv > z_stop:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short