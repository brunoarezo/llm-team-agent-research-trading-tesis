import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_lookback": (5, 30, "int"),
    "vol_lookback": (10, 60, "int"),
    "dip_z": (0.5, 3.0, "float"),
    "trend_lookback": (50, 300, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ret_lookback, vol_lookback, dip_z, trend_lookback, hold_max):
    close = df["close"]

    r = close / close.shift(ret_lookback) - 1

    bar_ret = close / close.shift(1) - 1
    vol = bar_ret.rolling(vol_lookback).std()

    rn = r / (vol * math.sqrt(ret_lookback))

    trend_ma = close.rolling(trend_lookback).mean()
    above_trend = close > trend_ma

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["vol"] = vol
    out["rn"] = rn
    out["trend_ma"] = trend_ma
    out["above_trend"] = above_trend.astype(float)

    return out


def generate_signals(df, ret_lookback, vol_lookback, dip_z, trend_lookback, hold_max):
    ind = indicators(df, ret_lookback, vol_lookback, dip_z, trend_lookback, hold_max)
    rn = ind["rn"]
    above_trend = ind["above_trend"] > 0.5

    valid = rn.notna() & above_trend.notna()

    entry_cond = (rn < -dip_z) & above_trend & valid
    exit_cond_price = (rn > 0) & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_vals = entry_cond.values
    exit_price_vals = exit_cond_price.values

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_price_vals[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits