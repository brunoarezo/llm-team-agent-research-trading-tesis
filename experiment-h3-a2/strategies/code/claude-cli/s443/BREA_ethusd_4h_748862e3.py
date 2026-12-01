import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (10, 40, "int"),
    "exit_lookback": (4, 16, "int"),
    "vol_mult": (1.0, 2.0, "float"),
    "activity_mult": (0.8, 1.5, "float"),
}


def indicators(df, entry_lookback, exit_lookback, vol_mult, activity_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prior_high = high.shift(1).rolling(entry_lookback).max()
    prior_low = low.shift(1).rolling(exit_lookback).min()

    bar_range = high - low
    range_median = bar_range.rolling(50).median()
    volume_median = volume.rolling(50).median()

    range_ratio = bar_range / range_median
    volume_ratio = volume / volume_median

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["bar_range"] = bar_range
    out["range_median"] = range_median
    out["range_ratio"] = range_ratio
    out["volume_median"] = volume_median
    out["volume_ratio"] = volume_ratio
    out["range_threshold"] = vol_mult
    out["activity_threshold"] = activity_mult
    return out


def generate_signals(df, entry_lookback, exit_lookback, vol_mult, activity_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prior_high = high.shift(1).rolling(entry_lookback).max()
    prior_low = low.shift(1).rolling(exit_lookback).min()

    bar_range = high - low
    range_median = bar_range.rolling(50).median()
    volume_median = volume.rolling(50).median()

    breakout = close > prior_high
    expansion = bar_range > (vol_mult * range_median)
    activity = volume > (activity_mult * volume_median)

    entries = breakout & expansion & activity
    entries = entries.fillna(False)

    exits = close < prior_low
    exits = exits.fillna(False)

    return entries, exits