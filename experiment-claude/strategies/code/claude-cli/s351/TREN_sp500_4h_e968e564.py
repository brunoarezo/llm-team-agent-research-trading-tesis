import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_long": (80, 250, "int"),
    "sma_short": (5, 30, "int"),
    "slope_n": (5, 40, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, sma_long, sma_short, slope_n, exit_n):
    close = df["close"]

    sma_long_s = close.rolling(sma_long).mean().shift(1)
    sma_short_s = close.rolling(sma_short).mean().shift(1)
    sma_long_ref = sma_long_s.shift(slope_n)
    slope = sma_long_s - sma_long_ref

    donchian_low = df["low"].rolling(exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long_s
    out["sma_short"] = sma_short_s
    out["sma_long_slope"] = slope
    out["donchian_low_exit"] = donchian_low
    return out


def generate_signals(df, sma_long, sma_short, slope_n, exit_n):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, sma_long, sma_short, slope_n, exit_n)

    trend_up = (close > ind["sma_long"]) & (ind["sma_long_slope"] > 0)
    pullback = close < ind["sma_short"]
    bar_recovering = close > open_

    entries = trend_up & pullback & bar_recovering
    entries = entries.fillna(False)

    exit_channel = close < ind["donchian_low_exit"]
    exit_trend_break = close < ind["sma_long"]

    exits = exit_channel | exit_trend_break
    exits = exits.fillna(False)

    return entries, exits