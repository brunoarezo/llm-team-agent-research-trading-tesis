import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 80, "int"),
    "slope_n": (5, 30, "int"),
    "range_lookback": (50, 150, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, fast_n, slow_n, slope_n, range_lookback, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    slow_ma_slope = slow_ma.diff(slope_n)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_slope_window = tr.rolling(slope_n).mean()
    atr_median_ref = atr_slope_window.rolling(range_lookback).median()

    lowest_exit = low.rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_ma_slope"] = slow_ma_slope
    out["atr_slope_window"] = atr_slope_window
    out["atr_median_ref"] = atr_median_ref
    out["lowest_exit"] = lowest_exit
    return out


def generate_signals(df, fast_n, slow_n, slope_n, range_lookback, exit_n):
    ind = indicators(df, fast_n, slow_n, slope_n, range_lookback, exit_n)
    close = df["close"]

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    slow_ma_slope = ind["slow_ma_slope"]
    atr_slope_window = ind["atr_slope_window"]
    atr_median_ref = ind["atr_median_ref"]
    lowest_exit = ind["lowest_exit"]

    trend_up = fast_ma > slow_ma
    slope_positive = slow_ma_slope > 0
    range_contracted = atr_slope_window < atr_median_ref

    entries = trend_up & slope_positive & range_contracted
    entries = entries.fillna(False)

    ma_cross_down = fast_ma < slow_ma
    breakdown = close < lowest_exit.shift(1)

    exits = ma_cross_down | breakdown
    exits = exits.fillna(False)

    return entries, exits