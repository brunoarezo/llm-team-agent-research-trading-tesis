import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_n": (3, 20, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.0, 4.0, "float"),
    "sma_long": (50, 300, "int"),
    "sma_exit": (5, 40, "int"),
}


def indicators(df, look_n, atr_n, atr_mult, sma_long, sma_exit):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    ret_n = close - close.shift(look_n)
    drop_threshold = -atr_mult * atr

    sma_long_series = close.rolling(sma_long).mean()
    sma_exit_series = close.rolling(sma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_n"] = ret_n
    out["drop_threshold"] = drop_threshold
    out["sma_long"] = sma_long_series
    out["sma_exit"] = sma_exit_series
    return out


def generate_signals(df, look_n, atr_n, atr_mult, sma_long, sma_exit):
    close = df["close"]
    ind = indicators(df, look_n, atr_n, atr_mult, sma_long, sma_exit)

    extreme_drop = ind["ret_n"] < ind["drop_threshold"]
    uptrend = close > ind["sma_long"]

    entries = (extreme_drop & uptrend).fillna(False)
    exits = (close > ind["sma_exit"]).fillna(False)

    return entries, exits