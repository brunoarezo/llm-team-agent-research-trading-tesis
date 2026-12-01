import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 30, "int"),
    "slow_ma": (30, 100, "int"),
    "slope_lookback": (5, 40, "int"),
    "exit_channel": (10, 60, "int"),
}


def indicators(df, fast_ma, slow_ma, slope_lookback, exit_channel):
    close = df["close"]

    fast = close.rolling(fast_ma).mean()
    slow = close.rolling(slow_ma).mean()
    slow_ref = slow.shift(slope_lookback)
    slope = slow - slow_ref
    exit_low = df["low"].rolling(exit_channel).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast
    out["slow_ma"] = slow
    out["slow_slope"] = slope
    out["exit_channel_low"] = exit_low
    return out


def generate_signals(df, fast_ma, slow_ma, slope_lookback, exit_channel):
    close = df["close"]

    fast = close.rolling(fast_ma).mean()
    slow = close.rolling(slow_ma).mean()
    slow_ref = slow.shift(slope_lookback)
    slope_up = slow > slow_ref

    fast_prev = fast.shift(1)
    slow_prev = slow.shift(1)

    cross_up = (fast_prev <= slow_prev) & (fast > slow)
    cross_down = (fast_prev >= slow_prev) & (fast < slow)

    entries = cross_up & slope_up

    exit_low = df["low"].rolling(exit_channel).min().shift(1)
    channel_break = close < exit_low

    exits = cross_down | channel_break

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits