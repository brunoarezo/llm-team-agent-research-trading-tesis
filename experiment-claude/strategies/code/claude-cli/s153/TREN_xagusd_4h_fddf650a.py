import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (40, 80, "int"),
    "exit_n": (10, 35, "int"),
    "slope_n": (20, 60, "int"),
    "slope_lag": (3, 15, "int"),
}


def indicators(df, don_n, exit_n, slope_n, slope_lag):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    entry_channel_high = high.shift(1).rolling(window=don_n, min_periods=don_n).max()
    exit_channel_low = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    sma_slope = close.rolling(window=slope_n, min_periods=slope_n).mean()
    sma_slope_lagged = sma_slope.shift(slope_lag)
    slope_value = sma_slope - sma_slope_lagged

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["sma_slope"] = sma_slope
    out["sma_slope_lagged"] = sma_slope_lagged
    out["slope_value"] = slope_value
    return out


def generate_signals(df, don_n, exit_n, slope_n, slope_lag):
    ind = indicators(df, don_n, exit_n, slope_n, slope_lag)
    close = df["close"]

    breakout_up = close > ind["entry_channel_high"]
    slope_positive = ind["sma_slope"] > ind["sma_slope_lagged"]
    slope_negative = ind["sma_slope"] < ind["sma_slope_lagged"]

    entries = breakout_up & slope_positive
    breakdown = close < ind["exit_channel_low"]
    exits = breakdown | slope_negative

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits