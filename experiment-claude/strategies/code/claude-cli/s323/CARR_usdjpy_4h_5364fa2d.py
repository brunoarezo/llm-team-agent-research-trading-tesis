import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (10, 35, "int"),
    "n_slow": (120, 280, "int"),
    "n_slope": (20, 80, "int"),
    "hold_max": (15, 50, "int"),
}


def indicators(df, n_fast, n_slow, n_slope, hold_max):
    close = df["close"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()
    sma_slow_prev = sma_slow.shift(n_slope)
    slope_up = sma_slow > sma_slow_prev

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["sma_slow_prev"] = sma_slow_prev
    out["slope_up"] = slope_up.astype(float)
    out["regime_ok"] = (slope_up & (close > sma_slow)).astype(float)
    out["pullback"] = ((close < sma_fast) & (close > sma_slow)).astype(float)

    return out


def generate_signals(df, n_fast, n_slow, n_slope, hold_max):
    close = df["close"]

    sma_fast = close.rolling(n_fast).mean().shift(1)
    sma_slow = close.rolling(n_slow).mean().shift(1)
    sma_slow_prev = sma_slow.shift(n_slope)

    regime_ok = (sma_slow > sma_slow_prev) & (close.shift(1) > sma_slow)
    pullback = (close.shift(1) < sma_fast) & (close.shift(1) > sma_slow)

    entries = (regime_ok & pullback).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    sma_fast_vals = sma_fast.values
    sma_slow_vals = sma_slow.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            c = close_vals[i]
            sf = sma_fast_vals[i]
            ss = sma_slow_vals[i]

            recovered = (not np.isnan(sf)) and (c > sf)
            broke_regime = (not np.isnan(ss)) and (c < ss)
            timed_out = bars_in_pos >= hold_max

            if recovered or broke_regime or timed_out:
                exits_vals[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_vals[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits