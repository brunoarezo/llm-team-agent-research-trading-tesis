import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_period": (5, 25, "int"),
    "slow_period": (20, 60, "int"),
    "slope_lookback": (3, 20, "int"),
    "exit_lookback": (5, 40, "int"),
}


def indicators(df, fast_period, slow_period, slope_lookback, exit_lookback):
    fast_ma = df["close"].rolling(window=fast_period).mean()
    slow_ma = df["close"].rolling(window=slow_period).mean()
    slow_ma_prev = slow_ma.shift(slope_lookback)
    slow_slope = slow_ma - slow_ma_prev
    bullish_bar = df["close"] > df["open"]
    exit_low = df["low"].rolling(window=exit_lookback).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_slope"] = slow_slope
    out["bullish_bar"] = bullish_bar.astype(float)
    out["exit_low"] = exit_low
    return out


def generate_signals(df, fast_period, slow_period, slope_lookback, exit_lookback):
    ind = indicators(df, fast_period, slow_period, slope_lookback, exit_lookback)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    slope_positive = ind["slow_slope"] > 0
    bullish_bar = ind["bullish_bar"] > 0
    fast_above_slow = fast_ma > slow_ma
    fast_below_slow = fast_ma < slow_ma

    entries = fast_above_slow & slope_positive & bullish_bar
    entries = entries.fillna(False)

    cross_down = fast_below_slow.fillna(False)
    breakdown = (df["close"] < ind["exit_low"]).fillna(False)

    exits = cross_down | breakdown

    valid = fast_ma.notna() & slow_ma.notna() & ind["slow_slope"].notna()
    entries = entries & valid
    exits = exits & valid

    return entries, exits