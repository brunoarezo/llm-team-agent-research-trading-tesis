import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (20, 150, "int"),
    "vol_window": (15, 100, "int"),
    "vol_mult": (0.5, 2.5, "float"),
    "exit_n": (10, 60, "int"),
}


def indicators(df, donchian_n, vol_window, vol_mult, exit_n):
    close = df["close"]
    volume = df["volume"]

    donchian_high = close.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()
    exit_low = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    vol_avg = volume.rolling(window=vol_window, min_periods=vol_window).mean()
    vol_ratio = volume / vol_avg

    breakout_strength = close - donchian_high
    vol_threshold = vol_avg * vol_mult

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["vol_threshold"] = vol_threshold
    out["breakout_strength"] = breakout_strength

    return out


def generate_signals(df, donchian_n, vol_window, vol_mult, exit_n):
    ind = indicators(df, donchian_n, vol_window, vol_mult, exit_n)
    close = df["close"]
    volume = df["volume"]

    valid = ind["donchian_high"].notna() & ind["vol_avg"].notna()

    entries = (close > ind["donchian_high"]) & (volume > ind["vol_threshold"]) & valid
    exits = (close < ind["exit_low"]) & ind["exit_low"].notna()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits