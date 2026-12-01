import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 90, "int"),
    "z_entry": (0.3, 2.0, "float"),
    "z_exit": (-0.5, 0.5, "float"),
    "max_hold": (10, 90, "int"),
}


def indicators(df, lookback, z_entry, z_exit, max_hold):
    close = df["close"]

    ret = close / close.shift(lookback) - 1.0

    bar_ret = close.pct_change()
    vol = bar_ret.rolling(window=lookback).std() * np.sqrt(lookback)
    vol = vol.replace(0.0, np.nan)

    z = ret / vol

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["z"] = z
    return out


def generate_signals(df, lookback, z_entry, z_exit, max_hold):
    ind = indicators(df, lookback, z_entry, z_exit, max_hold)
    z = ind["z"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    z_vals = z.values
    z_prev_vals = z.shift(1).values

    for i in range(n):
        if not in_position:
            if not np.isnan(z_prev_vals[i]) and z_prev_vals[i] >= z_entry:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            z_signal_exit = (not np.isnan(z_prev_vals[i])) and (z_prev_vals[i] <= z_exit)
            time_exit = bars_in_position >= max_hold
            if z_signal_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits