import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "trend_n": (20, 120, "int"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, don_n, vol_mult, trend_n, exit_n):
    high_prev = df["high"].rolling(don_n).max().shift(1)
    low_exit_prev = df["low"].rolling(exit_n).min().shift(1)
    vol_median_prev = df["volume"].rolling(don_n).median().shift(1)
    trend_ma = df["close"].rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = high_prev
    out["donchian_exit_low_prev"] = low_exit_prev
    out["volume_median_prev"] = vol_median_prev
    out["volume_ratio"] = df["volume"] / vol_median_prev
    out["trend_ma"] = trend_ma
    out["close"] = df["close"]
    return out


def generate_signals(df, don_n, vol_mult, trend_n, exit_n):
    ind = indicators(df, don_n, vol_mult, trend_n, exit_n)

    breakout = df["close"] > ind["donchian_high_prev"]
    activity_expansion = ind["volume_ratio"] > vol_mult
    above_trend = df["close"] > ind["trend_ma"]

    entries = breakout & activity_expansion & above_trend
    exits = df["close"] < ind["donchian_exit_low_prev"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits