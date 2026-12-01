import pandas as pd
import numpy as np

PARAM_SPACE = {
    "len_chan": (25, 90, "int"),
    "len_slope": (30, 150, "int"),
    "len_trail": (10, 60, "int"),
}


def indicators(df, len_chan, len_slope, len_trail):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hh_prev = high.rolling(len_chan).max().shift(1)
    ll_trail_prev = low.rolling(len_trail).min().shift(1)

    sma_slope = close.rolling(len_slope).mean()
    sma_slope_prev = sma_slope.shift(len_slope)
    slope_up = sma_slope > sma_slope_prev

    out = pd.DataFrame(index=df.index)
    out["hh_prev"] = hh_prev
    out["ll_trail_prev"] = ll_trail_prev
    out["sma_slope"] = sma_slope
    out["sma_slope_prev"] = sma_slope_prev
    out["slope_up"] = slope_up.astype(float)
    return out


def generate_signals(df, len_chan, len_slope, len_trail):
    close = df["close"]
    ind = indicators(df, len_chan, len_slope, len_trail)

    breakout = close > ind["hh_prev"]
    slope_ok = ind["slope_up"] > 0.5
    entries = (breakout & slope_ok).fillna(False)

    trail_exit = close < ind["ll_trail_prev"]
    structure_lost = close < ind["sma_slope"]
    exits = (trail_exit | structure_lost).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits