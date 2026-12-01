import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_channel": (10, 60, "int"),
    "exit_channel": (5, 40, "int"),
    "trend_ma": (50, 250, "int"),
}


def indicators(df, entry_channel, exit_channel, trend_ma):
    entry_high = df["high"].rolling(entry_channel).max().shift(1)
    exit_low = df["low"].rolling(exit_channel).min().shift(1)
    trend_sma = df["close"].rolling(trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_high"] = entry_high
    out["exit_low"] = exit_low
    out["trend_sma"] = trend_sma
    return out


def generate_signals(df, entry_channel, exit_channel, trend_ma):
    ind = indicators(df, entry_channel, exit_channel, trend_ma)

    entries = (df["close"] > ind["entry_high"]) & (df["close"] > ind["trend_sma"])
    exits = (df["close"] < ind["exit_low"]) | (df["close"] < ind["trend_sma"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits