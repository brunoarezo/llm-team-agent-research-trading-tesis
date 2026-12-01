import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_len": (20, 60, "int"),
    "exit_len": (8, 30, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, entry_len, exit_len, max_hold):
    close = df["close"]

    upper_channel = close.shift(1).rolling(window=entry_len, min_periods=entry_len).max()
    lower_channel = close.shift(1).rolling(window=exit_len, min_periods=exit_len).min()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["close"] = close
    return out


def generate_signals(df, entry_len, exit_len, max_hold):
    close = df["close"]

    upper_channel = close.shift(1).rolling(window=entry_len, min_periods=entry_len).max()
    lower_channel = close.shift(1).rolling(window=exit_len, min_periods=exit_len).min()

    entries = (close > upper_channel).fillna(False).copy()
    channel_exit = (close < lower_channel).fillna(False).copy()

    entries_arr = entries.to_numpy(copy=True)
    channel_exit_arr = channel_exit.to_numpy(copy=True)
    exits_arr = np.zeros(len(df), dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if channel_exit_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits