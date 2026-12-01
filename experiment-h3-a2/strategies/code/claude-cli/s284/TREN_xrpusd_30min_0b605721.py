import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 80, "int"),
    "exit_n": (5, 40, "int"),
    "slope_n": (5, 40, "int"),
    "hold_max": (20, 300, "int"),
}


def indicators(df, donchian_n, exit_n, slope_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    donchian_low = low.rolling(exit_n).min().shift(1)

    sma_fast = close.rolling(slope_n).mean()
    sma_fast_prev = sma_fast.shift(slope_n)
    slope = sma_fast - sma_fast_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_fast"] = sma_fast
    out["sma_fast_prev"] = sma_fast_prev
    out["slope"] = slope
    return out


def generate_signals(df, donchian_n, exit_n, slope_n, hold_max):
    close = df["close"]
    ind = indicators(df, donchian_n, exit_n, slope_n, hold_max)

    breakout = close > ind["donchian_high"]
    slope_positive = ind["slope"] > 0
    raw_entry = (breakout & slope_positive).fillna(False)

    trailing_exit = (close < ind["donchian_low"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()
    trailing_exit_vals = trailing_exit.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if trailing_exit_vals[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits