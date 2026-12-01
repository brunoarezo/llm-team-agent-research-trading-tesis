import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "breakout_lookback": (10, 80, "int"),
    "range_mult": (1.0, 3.0, "float"),
    "tick_mult": (1.0, 2.5, "float"),
    "exit_lookback": (3, 20, "int"),
}


def indicators(df, breakout_lookback, range_mult, tick_mult, exit_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prior_high_close = close.shift(1).rolling(breakout_lookback).max()
    prior_low_close = close.shift(1).rolling(exit_lookback).min()

    true_range = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    avg_true_range = true_range.rolling(20).mean()
    range_ratio = true_range / avg_true_range

    avg_volume = volume.rolling(20).mean()
    volume_ratio = volume / avg_volume

    out = pd.DataFrame(index=df.index)
    out["prior_high_close"] = prior_high_close
    out["prior_low_close"] = prior_low_close
    out["true_range"] = true_range
    out["avg_true_range"] = avg_true_range
    out["range_ratio"] = range_ratio
    out["avg_volume"] = avg_volume
    out["volume_ratio"] = volume_ratio
    out["range_mult_threshold"] = range_mult
    out["tick_mult_threshold"] = tick_mult
    return out


def generate_signals(df, breakout_lookback, range_mult, tick_mult, exit_lookback):
    ind = indicators(df, breakout_lookback, range_mult, tick_mult, exit_lookback)
    close = df["close"]

    breakout_cond = close > ind["prior_high_close"]
    range_cond = ind["range_ratio"] > range_mult
    volume_cond = ind["volume_ratio"] > tick_mult

    entries = (breakout_cond & range_cond & volume_cond).fillna(False)
    exits = (close < ind["prior_low_close"]).fillna(False)

    return entries, exits