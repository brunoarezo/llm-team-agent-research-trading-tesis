import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (10, 40, "int"),
    "exit_lookback": (5, 20, "int"),
    "trend_ma": (30, 80, "int"),
}


def indicators(df, entry_lookback, exit_lookback, trend_ma):
    prev_high_n = df["high"].rolling(window=entry_lookback).max().shift(1)
    prev_low_m = df["low"].rolling(window=exit_lookback).min().shift(1)
    sma_trend = df["close"].rolling(window=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_high_n"] = prev_high_n
    out["prev_low_m"] = prev_low_m
    out["sma_trend"] = sma_trend
    out["close"] = df["close"]
    return out


def generate_signals(df, entry_lookback, exit_lookback, trend_ma):
    ind = indicators(df, entry_lookback, exit_lookback, trend_ma)

    close = df["close"]

    breakout_up = close > ind["prev_high_n"]
    above_trend = close > ind["sma_trend"]
    entries = (breakout_up & above_trend).fillna(False)

    breakdown = close < ind["prev_low_m"]
    below_trend = close < ind["sma_trend"]
    exits = (breakdown | below_trend).fillna(False)

    return entries, exits