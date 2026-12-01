import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 60, "int"),
    "S": (3, 30, "int"),
    "L": (20, 100, "int"),
    "v": (1.0, 3.0, "float"),
}


def indicators(df, N, S, L, v):
    close = df["close"]
    volume = df["volume"]

    prev_high_N = close.shift(1).rolling(window=N, min_periods=N).max()
    prev_low_S = close.shift(1).rolling(window=S, min_periods=S).min()
    sma_L = close.rolling(window=L, min_periods=L).mean()
    median_vol_100 = volume.shift(1).rolling(window=100, min_periods=100).median()
    vol_ratio = volume / median_vol_100

    out = pd.DataFrame(index=df.index)
    out["prev_high_N"] = prev_high_N
    out["prev_low_S"] = prev_low_S
    out["sma_L"] = sma_L
    out["median_vol_100"] = median_vol_100
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, N, S, L, v):
    close = df["close"]
    ind = indicators(df, N, S, L, v)

    breakout = close > ind["prev_high_N"]
    volume_expansion = ind["vol_ratio"] > v
    above_sma = close > ind["sma_L"]

    entries = breakout & volume_expansion & above_sma
    entries = entries.fillna(False)

    exit_channel = close < ind["prev_low_S"]
    exit_sma = close < ind["sma_L"]
    exits = exit_channel | exit_sma
    exits = exits.fillna(False)

    return entries, exits