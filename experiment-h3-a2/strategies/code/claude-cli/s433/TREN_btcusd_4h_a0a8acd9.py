import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (15, 100, "int"),
    "exit_lookback": (3, 20, "int"),
    "trend_filter_ma": (50, 300, "int"),
}


def indicators(df, entry_lookback, exit_lookback, trend_filter_ma):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    entry_channel_high = high.shift(1).rolling(window=entry_lookback, min_periods=entry_lookback).max()
    exit_channel_low = low.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()
    trend_ma = close.rolling(window=trend_filter_ma, min_periods=trend_filter_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["trend_ma"] = trend_ma
    return out


def generate_signals(df, entry_lookback, exit_lookback, trend_filter_ma):
    ind = indicators(df, entry_lookback, exit_lookback, trend_filter_ma)
    close = df["close"]

    entries = (close > ind["entry_channel_high"]) & (close > ind["trend_ma"])
    exits = close < ind["exit_channel_low"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits