import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "low_window": (5, 40, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, vol_window, low_window, k_sigma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(vol_window, min_periods=vol_window).std()
    ma = close.rolling(vol_window, min_periods=vol_window).mean()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    prior_low_min = low.shift(1).rolling(low_window, min_periods=low_window).min()

    threshold = -k_sigma * vol

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["ma"] = ma
    out["close_pos"] = close_pos
    out["prior_low_min"] = prior_low_min
    out["threshold"] = threshold
    return out


def generate_signals(df, vol_window, low_window, k_sigma, hold_max):
    ind = indicators(df, vol_window, low_window, k_sigma, hold_max)
    close = df["close"]
    low = df["low"]

    capitulation = ind["ret"] < ind["threshold"]
    absorption = ind["close_pos"] > 0.66
    real_extension = low < ind["prior_low_min"]

    entries = (capitulation & absorption & real_extension).fillna(False)

    above_ma = (close > ind["ma"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if above_ma.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries.iloc[i]:
            in_position = True
            bars_held = 0

    entries = entries & ~entries.shift(1).fillna(False).astype(bool) | entries
    return entries, exits