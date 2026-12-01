import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.2, 3.0, "float"),
    "vol_mult": (1.1, 2.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n, k, vol_mult, hold_max):
    sma_close = df["close"].rolling(n, min_periods=n).mean()
    desv = df["close"].rolling(n, min_periods=n).std()
    banda_inf = sma_close - k * desv
    sma_vol = df["volume"].rolling(n, min_periods=n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_close"] = sma_close
    out["desv"] = desv
    out["banda_inf"] = banda_inf
    out["sma_vol"] = sma_vol
    out["dist_banda"] = df["close"] - banda_inf
    out["vol_ratio"] = df["volume"] / sma_vol
    return out


def generate_signals(df, n, k, vol_mult, hold_max):
    ind = indicators(df, n, k, vol_mult, hold_max)

    below = df["close"] < ind["banda_inf"]
    below_prev = below.shift(1).fillna(False).astype(bool)

    vol_high = df["volume"] > (vol_mult * ind["sma_vol"])

    entries = (below & below_prev & vol_high).fillna(False)

    exit_condition = df["close"] > ind["sma_close"]
    exit_condition = exit_condition.fillna(False)

    n_bars = len(df)
    entries_arr = entries.to_numpy()
    exit_cond_arr = exit_condition.to_numpy()
    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n_bars):
        if in_position:
            bars_in_position += 1
            if exit_cond_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits