import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 100, "int"),
    "vol_mult": (0.5, 3.0, "float"),
    "exit_lookback": (5, 40, "int"),
    "max_hold_bars": (30, 300, "int"),
}


def indicators(df, lookback, vol_mult, exit_lookback, max_hold_bars):
    close = df["close"]
    volume = df["volume"]

    prior_high = close.shift(1).rolling(window=lookback, min_periods=lookback).max()
    prior_low_exit = close.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()
    median_vol_50 = volume.rolling(window=50, min_periods=50).median()

    breakout_strength = close - prior_high
    volume_ratio = volume / median_vol_50

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low_exit"] = prior_low_exit
    out["median_vol_50"] = median_vol_50
    out["breakout_strength"] = breakout_strength
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, lookback, vol_mult, exit_lookback, max_hold_bars):
    ind = indicators(df, lookback, vol_mult, exit_lookback, max_hold_bars)
    close = df["close"]

    entries = (close > ind["prior_high"]) & (ind["volume_ratio"] > vol_mult)
    entries = entries.fillna(False)

    exit_signal = (close < ind["prior_low_exit"]).fillna(False)

    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    n = len(df)

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= max_hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits