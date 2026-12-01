import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "ma_fast": (10, 60, "int"),
    "ma_slow": (30, 150, "int"),
}


def indicators(df, don_n, exit_n, ma_fast, ma_slow):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    upper_channel = high.rolling(window=don_n, min_periods=don_n).max().shift(1)
    lower_exit_channel = low.rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    sma_fast = close.rolling(window=ma_fast, min_periods=ma_fast).mean()
    sma_slow = close.rolling(window=ma_slow, min_periods=ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_exit_channel"] = lower_exit_channel
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["slope_filter"] = sma_fast - sma_slow

    return out


def generate_signals(df, don_n, exit_n, ma_fast, ma_slow):
    ind = indicators(df, don_n, exit_n, ma_fast, ma_slow)
    close = df["close"]

    breakout_up = close > ind["upper_channel"]
    trend_up = ind["sma_fast"] > ind["sma_slow"]

    entries = breakout_up & trend_up

    breakdown = close < ind["lower_exit_channel"]
    trend_cross_down = (ind["sma_fast"] < ind["sma_slow"]) & (
        ind["sma_fast"].shift(1) >= ind["sma_slow"].shift(1)
    )

    exits = breakdown | trend_cross_down

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits