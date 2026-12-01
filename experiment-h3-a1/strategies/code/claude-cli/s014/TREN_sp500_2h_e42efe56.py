import pandas as pd
import numpy as np

PARAM_SPACE = {
    "s": (10, 60, "int"),
    "r": (3, 15, "int"),
    "R": (15, 60, "int"),
    "q": (3, 20, "int"),
    "h": (5, 40, "int"),
}


def indicators(df, s, r, R, q, h):
    close = df["close"]

    sma_s = close.rolling(window=s).mean()

    log_ret = np.log(close / close.shift(1))

    vol_r = log_ret.rolling(window=r).std()
    vol_R = log_ret.rolling(window=R).std()

    rolling_max_q = close.rolling(window=q).max()

    out = pd.DataFrame(index=df.index)
    out["sma_s"] = sma_s
    out["vol_r"] = vol_r
    out["vol_R"] = vol_R
    out["vol_ratio"] = vol_r / vol_R
    out["rolling_max_q"] = rolling_max_q
    out["close"] = close

    return out


def generate_signals(df, s, r, R, q, h):
    ind = indicators(df, s, r, R, q, h)
    close = df["close"]

    above_sma = close > ind["sma_s"]
    vol_expansion = ind["vol_r"] > ind["vol_R"]
    is_max_q = close >= ind["rolling_max_q"]

    entries = above_sma & vol_expansion & is_max_q
    entries = entries.fillna(False)

    below_sma = close < ind["sma_s"]
    below_sma = below_sma.fillna(False)

    exits = below_sma.copy()
    exits[:] = False

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    below_sma_arr = below_sma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            if below_sma_arr[i] or bars_in_position >= h:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits