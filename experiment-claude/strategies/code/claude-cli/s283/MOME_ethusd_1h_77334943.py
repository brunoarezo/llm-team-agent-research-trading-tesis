import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (20, 100, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_lookback": (20, 80, "int"),
    "trail_n": (10, 60, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, don_n, vol_mult, vol_lookback, trail_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_high = high.rolling(don_n).max().shift(1)
    trail_low = low.rolling(trail_n).min().shift(1)
    vol_avg = volume.rolling(vol_lookback).mean().shift(1)
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["trail_low"] = trail_low
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["breakout_strength"] = close - donchian_high
    return out


def generate_signals(df, don_n, vol_mult, vol_lookback, trail_n, hold_max):
    ind = indicators(df, don_n, vol_mult, vol_lookback, trail_n, hold_max)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    vol_ok = ind["vol_ratio"] > vol_mult
    entries_raw = breakout & vol_ok

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    trail_low = ind["trail_low"].to_numpy()
    entries_raw_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_hit = (not np.isnan(trail_low[i])) and (close_arr[i] < trail_low[i])
            time_hit = bars_held >= hold_max
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_raw_arr[i] and not np.isnan(trail_low[i]):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits