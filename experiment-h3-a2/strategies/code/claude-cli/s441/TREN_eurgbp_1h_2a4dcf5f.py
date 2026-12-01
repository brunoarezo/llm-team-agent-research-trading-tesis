import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (50, 350, "int"),
    "exit_lookback": (10, 100, "int"),
    "breakout_buffer": (0.0, 1.0, "float"),
    "atr_period": (10, 40, "int"),
}


def indicators(df, entry_lookback, exit_lookback, breakout_buffer, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    entry_channel = close.shift(1).rolling(
        window=entry_lookback, min_periods=entry_lookback
    ).max()
    exit_channel = close.shift(1).rolling(
        window=exit_lookback, min_periods=exit_lookback
    ).min()

    entry_threshold = entry_channel + breakout_buffer * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["entry_channel"] = entry_channel
    out["exit_channel"] = exit_channel
    out["entry_threshold"] = entry_threshold
    return out


def generate_signals(df, entry_lookback, exit_lookback, breakout_buffer, atr_period):
    ind = indicators(df, entry_lookback, exit_lookback, breakout_buffer, atr_period)
    close = df["close"]

    entries = (close > ind["entry_threshold"]) & ind["entry_threshold"].notna()
    exits = (close < ind["exit_channel"]) & ind["exit_channel"].notna()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits