import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel_window": (20, 100, "int"),
    "contraction_window": (5, 40, "int"),
    "contraction_thr": (0.5, 1.2, "float"),
    "exit_window": (5, 35, "int"),
    "hold_max": (20, 130, "int"),
}


def indicators(df, channel_window, contraction_window, contraction_thr, exit_window, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(14).mean().shift(1)

    channel_high = high.rolling(channel_window).max().shift(1)
    channel_low_exit = low.rolling(exit_window).min().shift(1)

    atr_short = atr.rolling(contraction_window).mean().shift(1)
    atr_long = atr.rolling(contraction_window * 4).mean().shift(1)
    vol_ratio = atr_short / atr_long

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["channel_high"] = channel_high
    out["channel_low_exit"] = channel_low_exit
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df, channel_window, contraction_window, contraction_thr, exit_window, hold_max):
    ind = indicators(df, channel_window, contraction_window, contraction_thr, exit_window, hold_max)

    close = df["close"]

    entries = (close > ind["channel_high"]) & (ind["vol_ratio"] <= contraction_thr)
    entries = entries.fillna(False)

    exit_breakout = (close < ind["channel_low_exit"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    exit_breakout_arr = exit_breakout.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_breakout_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits