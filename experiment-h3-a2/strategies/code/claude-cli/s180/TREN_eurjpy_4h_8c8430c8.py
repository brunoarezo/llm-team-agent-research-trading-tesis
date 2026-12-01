import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 80, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "vol_n": (10, 60, "int"),
}


def indicators(df, ma_fast, ma_slow, vol_mult, vol_n):
    fast = df["close"].rolling(window=ma_fast, min_periods=ma_fast).mean()
    slow = df["close"].rolling(window=ma_slow, min_periods=ma_slow).mean()

    vol_avg = df["volume"].shift(1).rolling(window=vol_n, min_periods=vol_n).mean()
    vol_ratio = df["volume"] / vol_avg

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = fast
    out["ma_slow"] = slow
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["vol_threshold"] = vol_avg * vol_mult
    return out


def generate_signals(df, ma_fast, ma_slow, vol_mult, vol_n):
    ind = indicators(df, ma_fast, ma_slow, vol_mult, vol_n)

    fast = ind["ma_fast"]
    slow = ind["ma_slow"]

    above = fast > slow
    prev_above = above.shift(1)

    cross_up = above & (~prev_above.fillna(False))
    cross_down = (~above) & (prev_above.fillna(False))

    vol_ok = df["volume"] > ind["vol_threshold"]

    entries = cross_up & vol_ok
    exits = cross_down

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits