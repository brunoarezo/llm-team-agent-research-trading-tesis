import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast": (10, 35, "int"),
    "slow": (50, 120, "int"),
    "slope_n": (3, 20, "int"),
}


def indicators(df, fast, slow, slope_n):
    fast_ma = df["close"].rolling(fast).mean()
    slow_ma = df["close"].rolling(slow).mean()
    slow_ma_ref = slow_ma.shift(slope_n)
    slope_positive = slow_ma > slow_ma_ref

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_ma_ref"] = slow_ma_ref
    out["slope_positive"] = slope_positive.astype(float)
    return out


def generate_signals(df, fast, slow, slope_n):
    fast_ma = df["close"].rolling(fast).mean()
    slow_ma = df["close"].rolling(slow).mean()
    slow_ma_ref = slow_ma.shift(slope_n)
    slope_positive = slow_ma > slow_ma_ref

    cross_up = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))

    entries = cross_up & slope_positive
    exits = (df["close"] < fast_ma) | (~slope_positive)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits