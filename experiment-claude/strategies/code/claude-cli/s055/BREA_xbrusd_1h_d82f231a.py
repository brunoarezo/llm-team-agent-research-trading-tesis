import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (20, 100, "int"),
    "m_exit": (5, 50, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, n_breakout, m_exit, hold_max):
    high_max_prev = df["high"].rolling(window=n_breakout, min_periods=n_breakout).max().shift(1)
    low_min_prev = df["low"].rolling(window=m_exit, min_periods=m_exit).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["high_max_prev_n"] = high_max_prev
    out["low_min_prev_m"] = low_min_prev
    out["dist_to_breakout"] = df["close"] - high_max_prev
    out["dist_to_trailing_stop"] = df["close"] - low_min_prev
    return out


def generate_signals(df, n_breakout, m_exit, hold_max):
    ind = indicators(df, n_breakout, m_exit, hold_max)

    entries = df["close"] > ind["high_max_prev_n"]
    entries = entries.fillna(False)

    exit_by_channel = df["close"] < ind["low_min_prev_m"]
    exit_by_channel = exit_by_channel.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_by_channel.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_channel_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits