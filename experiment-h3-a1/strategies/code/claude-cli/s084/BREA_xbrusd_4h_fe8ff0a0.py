import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "break_n": (10, 60, "int"),
    "exit_n": (5, 30, "int"),
    "upper_frac": (0.5, 0.85, "float"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, break_n, exit_n, upper_frac, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prior_high = high.rolling(break_n).max().shift(1)
    prior_low_exit = low.rolling(exit_n).min().shift(1)

    bar_range = high - low
    upper_third_level = low + upper_frac * bar_range

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low_exit"] = prior_low_exit
    out["upper_third_level"] = upper_third_level
    out["bar_range"] = bar_range
    out["max_hold"] = max_hold
    return out


def generate_signals(df, break_n, exit_n, upper_frac, max_hold):
    close = df["close"]
    ind = indicators(df, break_n, exit_n, upper_frac, max_hold)

    breakout_cond = close > ind["prior_high"]
    close_position_cond = close > ind["upper_third_level"]

    entries = (breakout_cond & close_position_cond).fillna(False)

    exit_channel = (close < ind["prior_low_exit"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_channel.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_channel_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits