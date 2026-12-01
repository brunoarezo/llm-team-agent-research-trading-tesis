import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (10, 100, "int"),
    "atr_len": (5, 40, "int"),
    "k_entry": (0.5, 3.0, "float"),
    "k_exit": (-0.75, 0.75, "float"),
}


def indicators(df, ma_len, atr_len, k_entry, k_exit):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.ewm(span=ma_len, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=atr_len, adjust=False).mean()

    upper_entry = ma + k_entry * atr
    upper_exit = ma + k_exit * atr

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "upper_entry": upper_entry,
            "upper_exit": upper_exit,
            "dist_in_atr": (close - ma) / atr.replace(0, np.nan),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, atr_len, k_entry, k_exit):
    ind = indicators(df, ma_len, atr_len, k_entry, k_exit)
    close = df["close"]

    entries = close > ind["upper_entry"]
    exits = close < ind["upper_exit"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits