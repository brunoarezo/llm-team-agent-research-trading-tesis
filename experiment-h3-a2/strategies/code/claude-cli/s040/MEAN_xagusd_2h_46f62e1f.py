import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (10, 40, "int"),
    "k_sd": (1.5, 3.5, "float"),
    "tick_lookback": (5, 30, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_ma, k_sd, tick_lookback, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(n_ma, min_periods=n_ma).mean()
    sd = close.rolling(n_ma, min_periods=n_ma).std()
    lower_band = ma - k_sd * sd

    deviation = (close - lower_band) / sd.replace(0, np.nan)

    tick_median = volume.rolling(tick_lookback, min_periods=tick_lookback).median()
    tick_contraction = volume / tick_median.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["deviation"] = deviation
    out["tick_median"] = tick_median
    out["tick_contraction"] = tick_contraction

    return out


def generate_signals(df, n_ma, k_sd, tick_lookback, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(n_ma, min_periods=n_ma).mean()
    sd = close.rolling(n_ma, min_periods=n_ma).std()
    lower_band = ma - k_sd * sd

    tick_median = volume.rolling(tick_lookback, min_periods=tick_lookback).median()

    extreme_dev = close < lower_band
    tick_shrinking = volume < tick_median

    entry_signal = extreme_dev & tick_shrinking
    entries = entry_signal.shift(1, fill_value=False)

    back_above_ma = close > ma

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entries_arr = entries.to_numpy()
    back_above_arr = back_above_ma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if back_above_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if entries_arr[i] and not in_position:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits