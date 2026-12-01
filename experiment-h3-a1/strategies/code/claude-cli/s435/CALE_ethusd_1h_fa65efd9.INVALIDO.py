import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "move_bars": (4, 12, "int"),
    "vol_window": (120, 500, "int"),
    "z_in": (1.2, 2.5, "float"),
    "act_max": (0.7, 1.0, "float"),
    "hold_bars": (12, 36, "int"),
}


def indicators(df, move_bars, vol_window, z_in, act_max, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close / close.shift(move_bars) - 1
    ret1 = close.pct_change(1)
    vol = ret1.rolling(vol_window, min_periods=vol_window).std()
    z = ret / (vol * math.sqrt(move_bars))

    vol_ma = volume.rolling(vol_window, min_periods=vol_window).mean()
    act = volume / vol_ma

    dow = df.index.dayofweek
    is_weekend = pd.Series(np.isin(dow, [5, 6]), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["z"] = z
    out["act"] = act
    out["is_weekend"] = is_weekend
    return out


def generate_signals(df, move_bars, vol_window, z_in, act_max, hold_bars):
    ind = indicators(df, move_bars, vol_window, z_in, act_max, hold_bars)
    z = ind["z"]
    act = ind["act"]
    is_weekend = ind["is_weekend"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = z.notna() & act.notna()
    raw_entry_cond = is_weekend & (z < -z_in) & (act < act_max) & valid

    in_position = False
    entry_idx = -1

    z_vals = z.values
    cond_vals = raw_entry_cond.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
        else:
            zi = z_vals[i]
            returned = (not np.isnan(zi)) and (zi > 0)
            held_long_enough = (i - entry_idx) >= hold_bars
            if returned or held_long_enough:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits