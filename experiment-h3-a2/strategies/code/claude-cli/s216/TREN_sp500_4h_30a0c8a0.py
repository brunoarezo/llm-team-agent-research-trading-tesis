import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (40, 160, "int"),
    "exit_n": (10, 60, "int"),
    "trend_n": (30, 200, "int"),
}


def indicators(df, entry_n, exit_n, trend_n):
    close = df["close"]

    entry_high = close.shift(1).rolling(entry_n).max()
    exit_low = close.shift(1).rolling(exit_n).min()
    trend_ma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_high"] = entry_high
    out["exit_low"] = exit_low
    out["trend_ma"] = trend_ma
    out["close"] = close
    return out


def generate_signals(df, entry_n, exit_n, trend_n):
    close = df["close"]

    entry_high = close.shift(1).rolling(entry_n).max()
    exit_low = close.shift(1).rolling(exit_n).min()
    trend_ma = close.rolling(trend_n).mean()

    entries = (close > entry_high) & (close > trend_ma)
    exits = (close < exit_low) | (close < trend_ma)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits