import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_n": (3, 30, "int"),
}


def indicators(df, don_n, vol_n, vol_mult, exit_n):
    high_prev = df["high"].rolling(don_n).max().shift(1)
    low_exit_prev = df["low"].rolling(exit_n).min().shift(1)
    vol_avg_prev = df["volume"].rolling(vol_n).mean().shift(1)
    vol_ratio = df["volume"] / vol_avg_prev

    out = pd.DataFrame(index=df.index)
    out["don_high_prev"] = high_prev
    out["exit_low_prev"] = low_exit_prev
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_ratio"] = vol_ratio
    out["vol_threshold"] = vol_mult
    return out


def generate_signals(df, don_n, vol_n, vol_mult, exit_n):
    ind = indicators(df, don_n, vol_n, vol_mult, exit_n)

    breakout = df["close"] > ind["don_high_prev"]
    vol_expansion = df["volume"] > (vol_mult * ind["vol_avg_prev"])

    entries = (breakout & vol_expansion).fillna(False)

    exits = (df["close"] < ind["exit_low_prev"]).fillna(False)

    return entries, exits