import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (20, 100, "int"),
    "slope_lag": (3, 20, "int"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, donchian_n, trend_n, slope_lag, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()
    exit_low = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    sma = close.rolling(window=trend_n, min_periods=trend_n).mean()
    sma_prev = sma.shift(slope_lag)
    sma_slope = sma - sma_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["sma_slope"] = sma_slope
    out["close"] = close

    return out


def generate_signals(df, donchian_n, trend_n, slope_lag, exit_n):
    ind = indicators(df, donchian_n, trend_n, slope_lag, exit_n)

    close = df["close"]
    donchian_high = ind["donchian_high"]
    exit_low = ind["exit_low"]
    sma = ind["sma"]
    sma_slope = ind["sma_slope"]

    entries = (
        (close > donchian_high)
        & (sma_slope > 0)
        & (close > sma)
    ).fillna(False)

    sma_prev_bar = sma.shift(1)
    close_prev_bar = close.shift(1)
    cross_below_sma = (close < sma) & (close_prev_bar >= sma_prev_bar)

    exits = (
        (close < exit_low)
        | cross_below_sma
    ).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits