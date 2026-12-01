import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "k_banda": (1.0, 4.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, sma_n, k_banda, vol_mult, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()
    std = close.rolling(sma_n, min_periods=sma_n).std()
    lower_band = sma - k_banda * std

    vol_ma50 = volume.rolling(50, min_periods=50).mean()

    prev_close = close.shift(1)
    prev_open = open_.shift(1)
    prev_volume = volume.shift(1)
    prev_vol_ma50 = vol_ma50.shift(1)
    prev_bearish = (prev_close < prev_open).astype(float)
    prev_vol_ratio = prev_volume / prev_vol_ma50

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["prev_volume"] = prev_volume
    out["prev_vol_ma50"] = prev_vol_ma50
    out["prev_vol_ratio"] = prev_vol_ratio
    out["prev_bearish"] = prev_bearish
    return out


def generate_signals(df, sma_n, k_banda, vol_mult, hold_max):
    ind = indicators(df, sma_n, k_banda, vol_mult, hold_max)
    close = df["close"]

    extreme_dev = close < ind["lower_band"]
    high_activity = ind["prev_vol_ratio"] > vol_mult
    prev_bearish = ind["prev_bearish"] > 0.5

    raw_entry = (extreme_dev & high_activity & prev_bearish).fillna(False)
    revert_exit = (close > ind["sma"]).fillna(False)

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    entry_vals = raw_entry.values
    revert_vals = revert_exit.values

    in_position = False
    bars_in_trade = 0

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if revert_vals[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits