import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_period": (200, 500, "int"),
    "ma_period": (20, 120, "int"),
    "exit_lookback": (5, 30, "int"),
}


def indicators(df, mom_period, ma_period, exit_lookback):
    close = df["close"]
    low = df["low"]

    momentum = close / close.shift(mom_period) - 1.0
    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()
    exit_level = low.rolling(window=exit_lookback, min_periods=exit_lookback).min().shift(1)

    out = pd.DataFrame(
        {
            "momentum": momentum,
            "ma": ma,
            "exit_level": exit_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, mom_period, ma_period, exit_lookback):
    close = df["close"]
    ind = indicators(df, mom_period, ma_period, exit_lookback)

    momentum = ind["momentum"]
    ma = ind["ma"]
    exit_level = ind["exit_level"]

    momentum_positive = momentum > 0
    above_ma = close > ma
    below_ma_prev = close.shift(1) <= ma.shift(1)

    cross_up = above_ma & below_ma_prev

    entries = cross_up & momentum_positive
    entries = entries.fillna(False)

    momentum_negative = momentum < 0
    stop_hit = close < exit_level

    exits = (stop_hit | momentum_negative).fillna(False)

    return entries, exits