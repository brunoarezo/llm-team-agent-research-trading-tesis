import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "move_bars": (3, 30, "int"),
    "vol_window": (50, 400, "int"),
    "z_in": (1.0, 3.5, "float"),
    "hold_bars": (4, 60, "int"),
}


def indicators(df, move_bars, vol_window, z_in, hold_bars):
    close = df["close"]

    ret = close / close.shift(move_bars) - 1
    bar_ret = close / close.shift(1) - 1
    vol = bar_ret.rolling(vol_window, min_periods=vol_window).std()

    denom = vol * math.sqrt(move_bars)
    z = ret / denom.replace(0.0, np.nan)

    dow = df.index.dayofweek
    is_weekend = pd.Series((dow == 5) | (dow == 6), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["z"] = z
    out["is_weekend"] = is_weekend
    return out


def generate_signals(df, move_bars, vol_window, z_in, hold_bars):
    ind = indicators(df, move_bars, vol_window, z_in, hold_bars)
    z = ind["z"]
    is_weekend = ind["is_weekend"]

    raw_entry = is_weekend & (z < -z_in)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    z_vals = z.to_numpy()
    entry_vals = raw_entry.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            z_now = z_vals[i]
            revert = (not np.isnan(z_now)) and (z_now > 0.0)
            timed_out = bars_in_pos >= hold_bars
            if revert or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits