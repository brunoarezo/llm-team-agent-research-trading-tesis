import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_devengo": (0, 23, "int"),
    "n_trend": (10, 60, "int"),
    "n_lookback": (5, 40, "int"),
    "k_pull": (0.2, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, hora_devengo, n_trend, n_lookback, k_pull, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    rolling_max = high.rolling(window=n_lookback, min_periods=n_lookback).max()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=n_lookback, min_periods=n_lookback).mean()

    pullback = rolling_max - close
    pull_threshold = k_pull * atr

    hour_of_bar = df.index.hour
    is_devengo_hour = pd.Series(
        (hour_of_bar == (hora_devengo % 24)).astype(int), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["rolling_max"] = rolling_max
    out["atr"] = atr
    out["pullback"] = pullback
    out["pull_threshold"] = pull_threshold
    out["is_devengo_hour"] = is_devengo_hour

    return out


def generate_signals(df, hora_devengo, n_trend, n_lookback, k_pull, hold_bars):
    close = df["close"]
    ind = indicators(df, hora_devengo, n_trend, n_lookback, k_pull, hold_bars)

    is_devengo_hour = ind["is_devengo_hour"] == 1
    above_trend = close > ind["sma_trend"]
    shallow_pullback = ind["pullback"] < ind["pull_threshold"]

    entries = is_devengo_hour & above_trend & shallow_pullback
    entries = entries.fillna(False).astype(bool)

    exit_by_time = entries.shift(hold_bars).fillna(False).astype(bool)
    exit_by_trend = (close < ind["sma_trend"]).fillna(False).astype(bool)

    exits = exit_by_time | exit_by_trend
    exits = exits.fillna(False).astype(bool)

    return entries, exits