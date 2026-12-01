import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (15, 60, "int"),
    "ma_n": (10, 50, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "exit_ma": (5, 30, "int"),
}


def indicators(df, lookback, ma_n, vol_mult, exit_ma):
    close = df["close"]
    volume = df["volume"]

    prev_close_max = close.shift(1).rolling(lookback).max()
    prev_close_min = close.shift(1).rolling(lookback).min()
    ma_trend = close.rolling(ma_n).mean()
    vol_avg = volume.rolling(ma_n).mean()
    exit_ma_line = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_close_max"] = prev_close_max
    out["prev_close_min"] = prev_close_min
    out["ma_trend"] = ma_trend
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = volume / vol_avg
    out["exit_ma_line"] = exit_ma_line
    return out


def generate_signals(df, lookback, ma_n, vol_mult, exit_ma):
    close = df["close"]
    ind = indicators(df, lookback, ma_n, vol_mult, exit_ma)

    breakout = close > ind["prev_close_max"]
    above_trend = close > ind["ma_trend"]
    high_activity = ind["vol_ratio"] > vol_mult

    entries = breakout & above_trend & high_activity

    below_exit_ma = close < ind["exit_ma_line"]
    below_prev_min = close < ind["prev_close_min"]
    exits = below_exit_ma | below_prev_min

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits