import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_n": (5, 25, "int"),
    "long_n": (30, 100, "int"),
    "k_squeeze": (0.35, 0.85, "float"),
    "exit_n": (5, 30, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, squeeze_n, long_n, k_squeeze, exit_n, hold_max):
    rng = df["high"] - df["low"]

    squeeze_avg = rng.rolling(squeeze_n).mean()
    long_avg = rng.rolling(long_n).mean()

    ratio = squeeze_avg / long_avg

    is_squeeze = ratio < k_squeeze

    prior_high = df["high"].rolling(squeeze_n).max().shift(1)
    breakout = df["close"] > prior_high

    exit_low = df["low"].rolling(exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["squeeze_avg"] = squeeze_avg
    out["long_avg"] = long_avg
    out["ratio"] = ratio
    out["is_squeeze"] = is_squeeze.astype(float)
    out["prior_high"] = prior_high
    out["breakout"] = breakout.astype(float)
    out["exit_low"] = exit_low

    return out


def generate_signals(df, squeeze_n, long_n, k_squeeze, exit_n, hold_max):
    ind = indicators(df, squeeze_n, long_n, k_squeeze, exit_n, hold_max)

    entries = (ind["is_squeeze"] > 0) & (ind["breakout"] > 0)
    entries = entries.fillna(False)

    exit_low = ind["exit_low"]
    stop_exit = df["close"] < exit_low
    stop_exit = stop_exit.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    stop_exit_arr = stop_exit.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if stop_exit_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits