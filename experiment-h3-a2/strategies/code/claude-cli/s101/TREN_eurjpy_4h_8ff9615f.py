import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel_n": (10, 60, "int"),
    "trend_n": (10, 80, "int"),
    "slope_n": (3, 20, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, channel_n, trend_n, slope_n, exit_n):
    close = df["close"]

    upper_channel = close.rolling(channel_n).max().shift(1)
    lower_exit_channel = close.rolling(exit_n).min().shift(1)

    trend_ma = close.rolling(trend_n).mean()
    ma_slope = trend_ma.diff(slope_n)

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_exit_channel"] = lower_exit_channel
    out["trend_ma"] = trend_ma
    out["ma_slope"] = ma_slope

    return out


def generate_signals(df, channel_n, trend_n, slope_n, exit_n):
    ind = indicators(df, channel_n, trend_n, slope_n, exit_n)
    close = df["close"]

    breakout_up = close > ind["upper_channel"]
    slope_positive = ind["ma_slope"] > 0
    entries = (breakout_up & slope_positive).fillna(False)

    breakdown = close < ind["lower_exit_channel"]
    slope_negative = ind["ma_slope"] < 0
    exits = (breakdown | slope_negative).fillna(False)

    return entries, exits