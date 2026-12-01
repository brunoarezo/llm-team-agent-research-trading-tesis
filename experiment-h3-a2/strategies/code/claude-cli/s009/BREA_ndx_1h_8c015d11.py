import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_channel": (8, 35, "int"),
    "exit_channel": (4, 18, "int"),
    "max_hold": (10, 60, "int"),
}


def indicators(df, entry_channel, exit_channel, max_hold):
    close = df["close"]

    upper_channel = close.shift(1).rolling(window=entry_channel, min_periods=entry_channel).max()
    lower_channel = close.shift(1).rolling(window=exit_channel, min_periods=exit_channel).min()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["max_hold"] = max_hold
    return out


def generate_signals(df, entry_channel, exit_channel, max_hold):
    close = df["close"]

    upper_channel = close.shift(1).rolling(window=entry_channel, min_periods=entry_channel).max()
    lower_channel = close.shift(1).rolling(window=exit_channel, min_periods=exit_channel).min()

    entry_signal = (close > upper_channel).to_numpy()
    exit_signal = (close < lower_channel).to_numpy()

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries_list[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_signal[i] or bars_in_trade >= max_hold:
                exits_list[i] = True
                in_position = False

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)

    return entries, exits