import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (4, 20, "int"),
    "lookback": (10, 60, "int"),
    "k": (1.0, 3.5, "float"),
    "ma_exit": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_ret, lookback, k, ma_exit, hold_max):
    close = df["close"]
    low = df["low"]

    ret = (close - close.shift(n_ret)) / close.shift(n_ret)
    sd = ret.rolling(lookback).std()
    lower_band = -k * sd

    ma = close.rolling(ma_exit).mean()

    min_prev_low = pd.concat([low.shift(1), low.shift(2)], axis=1).min(axis=1)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["ma_exit"] = ma
    out["min_prev_low"] = min_prev_low
    out["close"] = close
    return out


def generate_signals(df, n_ret, lookback, k, ma_exit, hold_max):
    close = df["close"]
    ind = indicators(df, n_ret, lookback, k, ma_exit, hold_max)

    ret = ind["ret"]
    lower_band = ind["lower_band"]
    ma = ind["ma_exit"]
    min_prev_low = ind["min_prev_low"]

    raw_signal = (ret < lower_band) & (close > min_prev_low)
    raw_signal = raw_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    ma_vals = ma.values
    signal_vals = raw_signal.values

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            cross_up = False
            if i > 0 and not np.isnan(ma_vals[i]) and not np.isnan(ma_vals[i - 1]):
                cross_up = (close_vals[i - 1] <= ma_vals[i - 1]) and (close_vals[i] > ma_vals[i])
            if cross_up or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if signal_vals[i]:
                if i + 1 < n:
                    entries.iloc[i + 1] = True
                    in_position = True
                    bars_in_pos = 0

    return entries, exits