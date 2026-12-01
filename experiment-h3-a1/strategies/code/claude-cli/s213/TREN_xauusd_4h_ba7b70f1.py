import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (30, 120, "int"),
    "slope_lookback": (3, 20, "int"),
    "pullback_atr": (0.1, 2.0, "float"),
    "atr_n": (7, 30, "int"),
}


def indicators(df, n_fast, n_slow, slope_lookback, pullback_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()
    sma_slow_prev = sma_slow.shift(slope_lookback)
    slope_slow = sma_slow - sma_slow_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    dist_to_fast = close - sma_fast
    pullback_threshold = pullback_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["slope_slow"] = slope_slow
    out["atr"] = atr
    out["dist_to_fast"] = dist_to_fast
    out["pullback_threshold"] = pullback_threshold
    return out


def generate_signals(df, n_fast, n_slow, slope_lookback, pullback_atr, atr_n):
    ind = indicators(df, n_fast, n_slow, slope_lookback, pullback_atr, atr_n)
    close = df["close"]

    trend_up = close > ind["sma_slow"]
    slope_positive = ind["slope_slow"] > 0
    not_lost_fast = close >= ind["sma_fast"]
    shallow_pullback = ind["dist_to_fast"] < ind["pullback_threshold"]

    entries = trend_up & slope_positive & not_lost_fast & shallow_pullback

    lost_fast = close < ind["sma_fast"]
    slope_turned_flat = ind["slope_slow"] <= 0
    exits = lost_fast | slope_turned_flat

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits