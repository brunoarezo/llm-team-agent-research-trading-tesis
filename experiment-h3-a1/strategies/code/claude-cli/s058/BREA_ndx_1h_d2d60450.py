import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (40, 60, "int"),
    "m_trend": (120, 200, "int"),
    "k_exit": (15, 25, "int"),
    "hold_max": (60, 100, "int"),
}


def indicators(df, n_breakout, m_trend, k_exit, hold_max):
    close = df["close"]

    rolling_high_n = close.rolling(window=n_breakout).max().shift(1)
    rolling_low_k = close.rolling(window=k_exit).min().shift(1)
    sma_m = close.rolling(window=m_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_high_n"] = rolling_high_n
    out["rolling_low_k"] = rolling_low_k
    out["sma_m"] = sma_m
    out["above_trend"] = close > sma_m
    out["breakout"] = close > rolling_high_n
    return out


def generate_signals(df, n_breakout, m_trend, k_exit, hold_max):
    close = df["close"]

    ind = indicators(df, n_breakout, m_trend, k_exit, hold_max)

    entries = ind["breakout"] & ind["above_trend"]
    entries = entries.fillna(False)

    trailing_stop = close < ind["rolling_low_k"]
    trailing_stop = trailing_stop.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    trailing_arr = trailing_stop.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if trailing_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits