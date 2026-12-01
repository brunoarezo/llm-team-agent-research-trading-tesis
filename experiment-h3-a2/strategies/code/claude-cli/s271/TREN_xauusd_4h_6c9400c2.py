import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "ma_fast": (10, 60, "int"),
    "ma_exit": (10, 60, "int"),
}


def indicators(df, donchian_n, ma_fast, ma_exit):
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)

    donchian_high = prev_high.rolling(window=donchian_n, min_periods=donchian_n).max()
    donchian_low_exit = prev_low.rolling(
        window=max(donchian_n // 2, 1), min_periods=max(donchian_n // 2, 1)
    ).min()

    sma_fast = df["close"].rolling(window=ma_fast, min_periods=ma_fast).mean()
    sma_exit = df["close"].rolling(window=ma_exit, min_periods=ma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_fast"] = sma_fast
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, donchian_n, ma_fast, ma_exit):
    ind = indicators(df, donchian_n, ma_fast, ma_exit)

    entries = (df["close"] > ind["donchian_high"]) & (df["close"] > ind["sma_fast"])
    exits = (df["close"] < ind["sma_exit"]) | (df["close"] < ind["donchian_low_exit"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits