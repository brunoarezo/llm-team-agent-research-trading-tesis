import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_lookback": (40, 280, "int"),
    "slope_lag": (6, 60, "int"),
    "atr_window": (10, 100, "int"),
    "trail_mult": (1.5, 4.5, "float"),
}


def indicators(df, trend_lookback, slope_lag, atr_window, trail_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(trend_lookback).mean()
    sma_prev = sma.shift(slope_lag)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_window).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["sma_slope"] = sma - sma_prev
    out["atr"] = atr
    out["trail_distance"] = trail_mult * atr
    return out


def generate_signals(df, trend_lookback, slope_lag, atr_window, trail_mult):
    close = df["close"]
    ind = indicators(df, trend_lookback, slope_lag, atr_window, trail_mult)

    sma = ind["sma"]
    sma_slope = ind["sma_slope"]
    trail_distance = ind["trail_distance"]

    base_entry = (close > sma) & (sma_slope > 0)
    base_entry = base_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    running_max_close = -np.inf

    close_vals = close.values
    entry_cond = base_entry.values
    trail_dist_vals = trail_distance.values

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                running_max_close = close_vals[i]
        else:
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            td = trail_dist_vals[i]
            if np.isnan(td):
                stop_hit = False
            else:
                stop_hit = close_vals[i] < (running_max_close - td)

            if stop_hit:
                exits[i] = True
                in_position = False
                running_max_close = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits