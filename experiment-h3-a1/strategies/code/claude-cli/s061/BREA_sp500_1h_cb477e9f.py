import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_period": (15, 45, "int"),
    "exit_period": (5, 20, "int"),
    "max_bars": (30, 90, "int"),
}


def indicators(df, entry_period, exit_period, max_bars):
    upper_channel = df["high"].rolling(entry_period).max().shift(1)
    lower_channel = df["low"].rolling(exit_period).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["close"] = df["close"]
    return out


def generate_signals(df, entry_period, exit_period, max_bars):
    upper_channel = df["high"].rolling(entry_period).max().shift(1)
    lower_channel = df["low"].rolling(exit_period).min().shift(1)

    entries = df["close"] > upper_channel
    exit_signal = df["close"] < lower_channel

    entries = entries.fillna(False)
    exit_signal = exit_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_signal.iloc[i] or bars_in_position >= max_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries.iloc[i]:
                in_position = True
                bars_in_position = 0

    return entries, exits