import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (60, 250, "int"),
    "pull_n": (10, 40, "int"),
    "pull_k": (0.5, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_n, pull_n, pull_k, hold_max):
    close = df["close"]

    trend_sma = close.rolling(trend_n).mean()
    pull_sma = close.rolling(pull_n).mean()
    pull_std = close.rolling(pull_n).std()
    lower_band = pull_sma - pull_k * pull_std

    out = pd.DataFrame(index=df.index)
    out["trend_sma"] = trend_sma
    out["pull_sma"] = pull_sma
    out["pull_std"] = pull_std
    out["lower_band"] = lower_band
    out["above_trend"] = (close > trend_sma).astype(float)
    out["below_lower_band"] = (close < lower_band).astype(float)
    return out


def generate_signals(df, trend_n, pull_n, pull_k, hold_max):
    close = df["close"]

    trend_sma = close.rolling(trend_n).mean()
    pull_sma = close.rolling(pull_n).mean()
    pull_std = close.rolling(pull_n).std()
    lower_band = pull_sma - pull_k * pull_std

    uptrend = close > trend_sma
    pullback = close < lower_band

    entries = (uptrend & pullback).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    pull_sma_arr = pull_sma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            back_above = (not np.isnan(pull_sma_arr[i])) and (close_arr[i] > pull_sma_arr[i])
            if back_above or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
                continue

        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits