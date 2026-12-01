import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_lookback": (10, 100, "int"),
    "range_mult": (1.0, 3.0, "float"),
    "vol_mult": (0.8, 3.0, "float"),
    "exit_lookback": (3, 30, "int"),
}


def indicators(df, entry_lookback, range_mult, vol_mult, exit_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    median_tr_20 = true_range.rolling(20, min_periods=20).median()
    median_vol_20 = volume.rolling(20, min_periods=20).median()

    upper_channel = close.shift(1).rolling(entry_lookback, min_periods=entry_lookback).max()
    lower_channel = close.shift(1).rolling(exit_lookback, min_periods=exit_lookback).min()

    range_ratio = true_range / median_tr_20
    vol_ratio = volume / median_vol_20

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["median_tr_20"] = median_tr_20
    out["range_ratio"] = range_ratio
    out["median_vol_20"] = median_vol_20
    out["vol_ratio"] = vol_ratio
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["close"] = close
    return out


def generate_signals(df, entry_lookback, range_mult, vol_mult, exit_lookback):
    ind = indicators(df, entry_lookback, range_mult, vol_mult, exit_lookback)

    close = df["close"]

    breakout = close > ind["upper_channel"]
    range_expansion = ind["range_ratio"] > range_mult
    volume_expansion = ind["vol_ratio"] > vol_mult

    entries = breakout & range_expansion & volume_expansion
    entries = entries.fillna(False)

    exits = close < ind["lower_channel"]
    exits = exits.fillna(False)

    return entries, exits