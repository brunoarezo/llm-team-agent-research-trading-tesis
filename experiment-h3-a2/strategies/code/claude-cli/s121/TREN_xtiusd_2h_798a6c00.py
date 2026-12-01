import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 100, "int"),
    "exit_n": (10, 60, "int"),
    "trend_n": (30, 150, "int"),
}


def indicators(df, entry_n, exit_n, trend_n):
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)

    upper_channel = high_prev.rolling(window=entry_n, min_periods=entry_n).max()
    lower_channel = low_prev.rolling(window=exit_n, min_periods=exit_n).min()
    trend_sma = df["close"].rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["trend_sma"] = trend_sma
    return out


def generate_signals(df, entry_n, exit_n, trend_n):
    ind = indicators(df, entry_n, exit_n, trend_n)

    close = df["close"]

    entries = (close > ind["upper_channel"]) & (close > ind["trend_sma"])
    exits = (close < ind["lower_channel"]) | (close < ind["trend_sma"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits