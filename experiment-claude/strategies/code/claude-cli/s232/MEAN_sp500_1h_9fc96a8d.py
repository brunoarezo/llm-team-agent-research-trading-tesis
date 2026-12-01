import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_mult": (1.3, 3.5, "float"),
    "vol_n": (10, 60, "int"),
    "low_n": (5, 40, "int"),
    "lower_third": (0.20, 0.45, "float"),
}


def indicators(df, vol_mult, vol_n, low_n, lower_third):
    vol_n = int(vol_n)
    low_n = int(low_n)

    avg_vol = df["volume"].rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = df["volume"] / avg_vol

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0.0, np.nan)

    prior_low = df["low"].shift(1).rolling(low_n, min_periods=low_n).min()

    out = pd.DataFrame(index=df.index)
    out["avg_vol"] = avg_vol
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["prior_low"] = prior_low
    return out


def generate_signals(df, vol_mult, vol_n, low_n, lower_third):
    ind = indicators(df, vol_mult, vol_n, low_n, lower_third)

    spike = ind["vol_ratio"] > vol_mult
    weak_close = ind["close_pos"] < lower_third
    new_low = df["close"] < ind["prior_low"]

    entries = (spike & weak_close & new_low).fillna(False)

    exits = (df["close"] > ind["avg_vol_close_proxy"]) if False else None
    exits = (df["close"] > df["close"].rolling(vol_n, min_periods=vol_n).mean()).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits