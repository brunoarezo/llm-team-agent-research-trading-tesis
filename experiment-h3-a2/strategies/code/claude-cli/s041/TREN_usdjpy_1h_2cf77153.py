import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_don": (10, 40, "int"),
    "n_slow": (100, 300, "int"),
    "n_slope": (10, 60, "int"),
    "n_exit": (5, 20, "int"),
}


def indicators(df, n_don, n_slow, n_slope, n_exit):
    close = df["close"]

    donchian_high = close.shift(1).rolling(window=n_don, min_periods=n_don).max()
    donchian_low_exit = close.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()
    sma_slow_past = sma_slow.shift(n_slope)
    slope = sma_slow - sma_slow_past

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_slow"] = sma_slow
    out["sma_slow_past"] = sma_slow_past
    out["slope"] = slope
    out["close"] = close

    return out


def generate_signals(df, n_don, n_slow, n_slope, n_exit):
    ind = indicators(df, n_don, n_slow, n_slope, n_exit)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    above_trend = close > ind["sma_slow"]
    slope_positive = ind["slope"] > 0

    entries = breakout_up & above_trend & slope_positive
    entries = entries.fillna(False)

    breakout_down = close < ind["donchian_low_exit"]
    trend_broken = close < ind["sma_slow"]

    exits = breakout_down | trend_broken
    exits = exits.fillna(False)

    return entries, exits