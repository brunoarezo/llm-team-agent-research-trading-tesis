import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (100, 300, "int"),
    "slope_n": (5, 40, "int"),
    "pull_n": (3, 20, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, trend_n, slope_n, pull_n, max_hold):
    close = df["close"]

    sma_trend = close.rolling(trend_n).mean()
    sma_trend_ref = sma_trend.shift(slope_n)
    sma_slope = sma_trend - sma_trend_ref

    pullback_low = close.shift(1).rolling(pull_n).min()
    pullback_high = close.shift(1).rolling(pull_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_slope"] = sma_slope
    out["pullback_low"] = pullback_low
    out["pullback_high"] = pullback_high
    out["close_above_trend"] = (close > sma_trend).astype(float)
    out["close_below_pullback_low"] = (close < pullback_low).astype(float)

    return out


def generate_signals(df, trend_n, slope_n, pull_n, max_hold):
    close = df["close"]
    ind = indicators(df, trend_n, slope_n, pull_n, max_hold)

    uptrend = (ind["sma_slope"] > 0) & (close > ind["sma_trend"])
    pullback = close < ind["pullback_low"]

    entries = (uptrend & pullback).fillna(False)

    exit_breakout = close > ind["pullback_high"]
    exit_trend_break = close < ind["sma_trend"]

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_breakout_arr = exit_breakout.fillna(False).to_numpy()
    exit_trend_break_arr = exit_trend_break.fillna(False).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_breakout_arr[i] or exit_trend_break_arr[i] or bars_in_trade >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits