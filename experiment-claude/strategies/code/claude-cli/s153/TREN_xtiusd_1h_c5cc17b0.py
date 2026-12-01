import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 60, "int"),
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 100, "int"),
    "vol_mult": (1.0, 3.0, "float"),
}


def indicators(df, break_n, fast_n, slow_n, vol_mult):
    highest_break = df["high"].rolling(break_n).max().shift(1)
    lowest_break = df["low"].rolling(break_n).min().shift(1)

    fast_ma = df["close"].rolling(fast_n).mean()
    slow_ma = df["close"].rolling(slow_n).mean()

    vol_avg = df["volume"].rolling(slow_n).mean().shift(1)
    vol_threshold = vol_mult * vol_avg
    vol_ratio = df["volume"] / vol_avg

    out = pd.DataFrame(index=df.index)
    out["highest_break"] = highest_break
    out["lowest_break"] = lowest_break
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["vol_avg"] = vol_avg
    out["vol_threshold"] = vol_threshold
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, break_n, fast_n, slow_n, vol_mult):
    ind = indicators(df, break_n, fast_n, slow_n, vol_mult)

    trend_up = ind["fast_ma"] > ind["slow_ma"]
    trend_down = ind["fast_ma"] < ind["slow_ma"]

    breakout_up = df["close"] > ind["highest_break"]
    breakout_down = df["close"] < ind["lowest_break"]

    vol_expansion = df["volume"] > ind["vol_threshold"]

    entries = breakout_up & trend_up & vol_expansion
    exits = breakout_down | trend_down

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits