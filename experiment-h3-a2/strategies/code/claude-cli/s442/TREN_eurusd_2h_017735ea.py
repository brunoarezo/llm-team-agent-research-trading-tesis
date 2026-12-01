import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (20, 100, "int"),
    "exit_lookback": (5, 30, "int"),
    "atr_buffer": (0.0, 1.5, "float"),
}


def indicators(df, entry_lookback, exit_lookback, atr_buffer):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    entry_high = close.shift(1).rolling(window=entry_lookback, min_periods=entry_lookback).max()
    exit_low = close.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()

    entry_threshold = entry_high + atr_buffer * atr20

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["entry_high"] = entry_high
    out["exit_low"] = exit_low
    out["entry_threshold"] = entry_threshold
    out["close"] = close

    return out


def generate_signals(df, entry_lookback, exit_lookback, atr_buffer):
    ind = indicators(df, entry_lookback, exit_lookback, atr_buffer)

    close = ind["close"]
    entry_threshold = ind["entry_threshold"]
    exit_low = ind["exit_low"]

    entries = (close > entry_threshold) & entry_threshold.notna()
    exits = (close < exit_low) & exit_low.notna()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits