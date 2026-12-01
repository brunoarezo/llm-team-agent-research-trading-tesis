import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_len": (30, 90, "int"),
    "exit_len": (10, 40, "int"),
    "max_hold": (10, 80, "int"),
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

    entries = close > upper_channel
    exit_signal = close < lower_channel

    entries = entries.fillna(False)
    exit_signal = exit_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_signal_arr = exit_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_signal_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits