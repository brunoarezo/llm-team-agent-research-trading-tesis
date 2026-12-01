import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "stretch_bars": (8, 48, "int"),
    "vol_window": (48, 192, "int"),
    "z_in": (1.5, 3.0, "float"),
    "act_mult": (1.5, 3.0, "float"),
    "hold_bars": (8, 64, "int"),
}


def indicators(df, stretch_bars, vol_window, z_in, act_mult, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret_1 = close.pct_change(1)
    ret_n = close / close.shift(stretch_bars) - 1
    vol = ret_1.rolling(vol_window).std()

    denom = vol * math.sqrt(stretch_bars)
    z = ret_n / denom.replace(0, np.nan)

    vol_ma = volume.rolling(vol_window).mean()
    act_ratio = volume / vol_ma.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol"] = vol
    out["z"] = z
    out["act_ratio"] = act_ratio
    return out


def generate_signals(df, stretch_bars, vol_window, z_in, act_mult, hold_bars):
    ind = indicators(df, stretch_bars, vol_window, z_in, act_mult, hold_bars)
    z = ind["z"]
    act_ratio = ind["act_ratio"]

    raw_entry = (z < -z_in) & (act_ratio > act_mult)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    z_vals = z.values
    entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            zi = z_vals[i]
            z_cross_up = (not np.isnan(zi)) and (zi > 0)
            if z_cross_up or bars_in_pos >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits