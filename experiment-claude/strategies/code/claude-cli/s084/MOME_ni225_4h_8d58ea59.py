import pandas as pd
import numpy as np

PARAM_SPACE = {
    "long_n": (60, 240, "int"),
    "short_n": (5, 30, "int"),
    "max_hold": (10, 120, "int"),
}


def indicators(df, long_n, short_n, max_hold):
    long_ret = df["close"] / df["close"].shift(long_n) - 1.0
    short_ret = df["close"] / df["close"].shift(short_n) - 1.0

    out = pd.DataFrame(index=df.index)
    out["long_ret"] = long_ret
    out["short_ret"] = short_ret
    return out


def generate_signals(df, long_n, short_n, max_hold):
    ind = indicators(df, long_n, short_n, max_hold)
    long_ret = ind["long_ret"]
    short_ret = ind["short_ret"]

    long_positive = long_ret > 0
    short_positive = short_ret > 0

    entries = long_positive & short_positive
    entries = entries.fillna(False)

    long_turned_negative = long_ret < 0
    long_turned_negative = long_turned_negative.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_signal_arr = long_turned_negative.to_numpy()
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