import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (5, 30, "int"),
    "M": (2, 15, "int"),
    "H": (3, 40, "int"),
    "f": (0.8, 2.5, "float"),
    "vol_lookback": (20, 100, "int"),
}


def indicators(df, N, M, H, f, vol_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prior_high_N = high.rolling(N).max().shift(1)
    prior_low_M = low.rolling(M).min().shift(1)
    median_vol = volume.rolling(vol_lookback).median().shift(1)
    vol_threshold = median_vol * f

    out = pd.DataFrame(index=df.index)
    out["prior_high_N"] = prior_high_N
    out["prior_low_M"] = prior_low_M
    out["median_vol"] = median_vol
    out["vol_threshold"] = vol_threshold
    out["volume"] = volume
    out["close"] = close
    out["breakout_margin"] = close - prior_high_N
    out["vol_excess"] = volume - vol_threshold
    return out


def generate_signals(df, N, M, H, f, vol_lookback):
    ind = indicators(df, N, M, H, f, vol_lookback)

    breakout_up = df["close"] > ind["prior_high_N"]
    volume_expansion = df["volume"] > ind["vol_threshold"]

    entries = (breakout_up & volume_expansion).fillna(False)

    breakdown = df["close"] < ind["prior_low_M"]
    breakdown = breakdown.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    breakdown_arr = breakdown.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if breakdown_arr[i] or bars_in_trade >= H:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits