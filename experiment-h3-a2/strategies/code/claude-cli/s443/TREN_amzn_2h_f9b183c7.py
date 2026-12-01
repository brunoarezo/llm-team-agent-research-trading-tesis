import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_lookback": (10, 100, "int"),
    "exit_lookback": (3, 25, "int"),
    "activity_window": (20, 160, "int"),
    "activity_mult": (0.7, 1.8, "float"),
}


def indicators(df, entry_lookback, exit_lookback, activity_window, activity_mult):
    close = df["close"]
    volume = df["volume"]

    entry_channel_high = close.shift(1).rolling(entry_lookback).max()
    exit_channel_low = close.shift(1).rolling(exit_lookback).min()
    volume_median = volume.shift(1).rolling(activity_window).median()
    activity_threshold = volume_median * activity_mult

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["volume_median"] = volume_median
    out["activity_threshold"] = activity_threshold
    out["volume"] = volume
    out["close"] = close
    return out


def generate_signals(df, entry_lookback, exit_lookback, activity_window, activity_mult):
    ind = indicators(df, entry_lookback, exit_lookback, activity_window, activity_mult)

    close = df["close"]
    volume = df["volume"]

    breakout = close > ind["entry_channel_high"]
    active = volume > ind["activity_threshold"]

    entries = (breakout & active).fillna(False)
    exits = (close < ind["exit_channel_low"]).fillna(False)

    return entries, exits