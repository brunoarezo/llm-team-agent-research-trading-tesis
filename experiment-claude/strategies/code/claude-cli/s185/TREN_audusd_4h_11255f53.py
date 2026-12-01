import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 80, "int"),
    "slope_lag": (5, 40, "int"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, donchian_n, fast_n, slow_n, slope_lag, exit_n):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    exit_low = close.shift(1).rolling(exit_n).min()

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()
    slow_ma_lag = slow_ma.shift(slope_lag)
    slow_slope = slow_ma - slow_ma_lag

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_ma_lag"] = slow_ma_lag
    out["slow_slope"] = slow_slope
    out["ma_diff"] = fast_ma - slow_ma
    return out


def generate_signals(df, donchian_n, fast_n, slow_n, slope_lag, exit_n):
    close = df["close"]

    ind = indicators(df, donchian_n, fast_n, slow_n, slope_lag, exit_n)

    breakout = close > ind["donchian_high"]
    trend_up = ind["fast_ma"] > ind["slow_ma"]
    slope_up = ind["slow_slope"] > 0

    entries = breakout & trend_up & slope_up
    entries = entries.fillna(False)

    exit_break = close < ind["exit_low"]

    fast_prev = ind["fast_ma"].shift(1)
    slow_prev = ind["slow_ma"].shift(1)
    cross_down = (fast_prev >= slow_prev) & (ind["fast_ma"] < ind["slow_ma"])
    cross_down = cross_down.fillna(False)

    exits = exit_break | cross_down
    exits = exits.fillna(False)

    return entries, exits