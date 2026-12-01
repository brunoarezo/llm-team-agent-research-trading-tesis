import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 300, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "vol_pct": (40, 95, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, vol_pct, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(z_window, min_periods=z_window).mean()
    std = spread.rolling(z_window, min_periods=z_window).std()
    z = (spread - mean) / std

    vol_hist_window = z_window * 4
    vol_rank = std.rolling(vol_hist_window, min_periods=vol_hist_window).apply(
        lambda x: (pd.Series(x).rank(pct=True).iloc[-1]) * 100.0, raw=False
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, vol_pct, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, vol_pct, hold_max)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    low_vol = vol_rank <= vol_pct

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0
    bars_in_pos = 0

    z_vals = z.values
    low_vol_vals = low_vol.values

    for i in range(n):
        zi = z_vals[i]
        lv = low_vol_vals[i]

        if np.isnan(zi) or (isinstance(lv, float) and np.isnan(lv)):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -z_entry and lv:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry and lv:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi > -z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short