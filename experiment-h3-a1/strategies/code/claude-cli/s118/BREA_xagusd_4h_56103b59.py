import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (5, 40, "int"),
    "M": (60, 250, "int"),
    "N_out": (3, 30, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, N, M, N_out, hold_max):
    close = df["close"]

    highest_N = df["high"].rolling(window=N).max().shift(1)
    sma_M = close.rolling(window=M).mean()
    lowest_Nout = df["low"].rolling(window=N_out).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["highest_N"] = highest_N
    out["sma_M"] = sma_M
    out["lowest_Nout"] = lowest_Nout
    out["close"] = close
    return out


def generate_signals(df, N, M, N_out, hold_max):
    ind = indicators(df, N, M, N_out, hold_max)
    close = ind["close"]

    breakout = close > ind["highest_N"]
    trend_up = close > ind["sma_M"]

    entries_raw = (breakout & trend_up).fillna(False)

    below_lowest = (close < ind["lowest_Nout"]).fillna(False)
    below_sma = (close < ind["sma_M"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries_raw.to_numpy()
    below_lowest_arr = below_lowest.to_numpy()
    below_sma_arr = below_sma.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if below_lowest_arr[i] or below_sma_arr[i] or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits