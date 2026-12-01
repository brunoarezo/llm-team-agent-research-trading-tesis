import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_lookback": (5, 40, "int"),
    "range_mult": (0.75, 2.5, "float"),
    "exit_lookback": (3, 15, "int"),
    "ma_exit": (15, 90, "int"),
}


def indicators(df, entry_lookback, range_mult, exit_lookback, ma_exit):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prior_high_max = high.shift(1).rolling(window=entry_lookback, min_periods=entry_lookback).max()
    prior_low_min = low.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()

    bar_range = high - low
    median_range_40 = bar_range.shift(1).rolling(window=40, min_periods=40).median()

    sma_exit = close.rolling(window=ma_exit, min_periods=ma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["prior_low_min"] = prior_low_min
    out["bar_range"] = bar_range
    out["median_range_40"] = median_range_40
    out["range_ratio"] = bar_range / median_range_40
    out["sma_exit"] = sma_exit
    out["close"] = close

    return out


def generate_signals(df, entry_lookback, range_mult, exit_lookback, ma_exit):
    ind = indicators(df, entry_lookback, range_mult, exit_lookback, ma_exit)

    close = df["close"]

    breakout_level = ind["prior_high_max"]
    range_expansion = ind["bar_range"] > (range_mult * ind["median_range_40"])

    entries = (close > breakout_level) & range_expansion
    entries = entries.fillna(False)

    exit_channel = close < ind["prior_low_min"]
    exit_ma = close < ind["sma_exit"]

    exits = exit_channel | exit_ma
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits