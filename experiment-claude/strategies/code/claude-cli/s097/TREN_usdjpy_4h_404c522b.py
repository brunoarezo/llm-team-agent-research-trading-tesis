import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (20, 100, "int"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()
    exit_low = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()
    trend_sma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["trend_sma"] = trend_sma
    out["close"] = close
    return out


def generate_signals(df, donchian_n, trend_n, exit_n):
    ind = indicators(df, donchian_n, trend_n, exit_n)

    close = ind["close"]
    donchian_high = ind["donchian_high"]
    exit_low = ind["exit_low"]
    trend_sma = ind["trend_sma"]

    entries = (close > donchian_high) & (close > trend_sma)
    exits = (close < exit_low) | (close < trend_sma)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits