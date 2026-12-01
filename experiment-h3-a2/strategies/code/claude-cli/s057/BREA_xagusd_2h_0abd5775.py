import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "vol_avg_n": (20, 100, "int"),
    "mult": (1.0, 3.0, "float"),
}


def indicators(df, don_n, exit_n, vol_avg_n, mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_high = high.shift(1).rolling(window=don_n, min_periods=don_n).max()
    donchian_low_exit = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    vol_avg = volume.rolling(window=vol_avg_n, min_periods=vol_avg_n).mean()
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["vol_threshold"] = mult * vol_avg
    return out


def generate_signals(df, don_n, exit_n, vol_avg_n, mult):
    ind = indicators(df, don_n, exit_n, vol_avg_n, mult)
    close = df["close"]
    volume = df["volume"]

    entries = (close > ind["donchian_high"]) & (volume > ind["vol_threshold"])
    exits = close < ind["donchian_low_exit"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits