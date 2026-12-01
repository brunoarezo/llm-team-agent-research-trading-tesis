import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "vol_win": (20, 80, "int"),
    "k": (1.0, 4.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, lookback, vol_win, k, hold_max):
    close = df["close"]
    low = df["low"]

    ret1 = close.pct_change()
    cum_ret = close.pct_change(lookback)

    roll_ret_std = ret1.rolling(lookback).std()
    vol_ref = roll_ret_std.rolling(vol_win).std()

    threshold = -k * vol_ref

    sma = close.rolling(lookback).mean()

    stopped_making_new_low = close > low

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["vol_ref"] = vol_ref
    out["threshold"] = threshold
    out["sma"] = sma
    out["stopped_making_new_low"] = stopped_making_new_low.astype(float)
    return out


def generate_signals(df, lookback, vol_win, k, hold_max):
    close = df["close"]
    low = df["low"]

    ret1 = close.pct_change()
    cum_ret = close.pct_change(lookback)

    roll_ret_std = ret1.rolling(lookback).std()
    vol_ref = roll_ret_std.rolling(vol_win).std()

    threshold = -k * vol_ref

    sma = close.rolling(lookback).mean()

    stopped_making_new_low = close > low

    raw_entry = (cum_ret < threshold) & stopped_making_new_low
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    close_vals = close.values
    sma_vals = sma.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_cond = False
            if not np.isnan(sma_vals[i]) and close_vals[i] > sma_vals[i]:
                exit_cond = True
            if bars_held >= hold_max:
                exit_cond = True
            if exit_cond:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s