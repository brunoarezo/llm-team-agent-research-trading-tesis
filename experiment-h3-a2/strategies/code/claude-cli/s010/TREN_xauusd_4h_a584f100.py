import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_channel": (10, 40, "int"),
    "trend_sma": (30, 80, "int"),
    "exit_sma": (10, 40, "int"),
    "exit_channel": (5, 25, "int"),
}


def indicators(df, entry_channel, trend_sma, exit_sma, exit_channel):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(entry_channel).max().shift(1)
    donchian_low = low.rolling(exit_channel).min().shift(1)
    sma_trend = close.rolling(trend_sma).mean()
    sma_exit = close.rolling(exit_sma).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_trend"] = sma_trend
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, entry_channel, trend_sma, exit_sma, exit_channel):
    ind = indicators(df, entry_channel, trend_sma, exit_sma, exit_channel)
    close = df["close"]

    entries = (close > ind["donchian_high"]) & (close > ind["sma_trend"])
    exits = (close < ind["sma_exit"]) | (close < ind["donchian_low"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits