import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (30, 90, "int"),
    "sma_trend": (30, 150, "int"),
    "exit_n": (10, 40, "int"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, donchian_n, sma_trend, exit_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(window=donchian_n).max()
    donchian_low_exit = low.shift(1).rolling(window=exit_n).min()
    sma = close.shift(1).rolling(window=sma_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_trend"] = sma
    out["close"] = close
    return out


def generate_signals(df, donchian_n, sma_trend, exit_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(window=donchian_n).max()
    donchian_low_exit = low.shift(1).rolling(window=exit_n).min()
    sma = close.shift(1).rolling(window=sma_trend).mean()

    entries = (close > donchian_high) & (close > sma)
    entries = entries.fillna(False)

    raw_exit = (close < donchian_low_exit).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    raw_exit_arr = raw_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if raw_exit_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits