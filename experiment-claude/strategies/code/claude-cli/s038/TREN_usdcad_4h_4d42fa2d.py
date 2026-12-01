import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapido": (5, 25, "int"),
    "n_lento": (30, 100, "int"),
    "mult_atr": (0.7, 2.0, "float"),
    "n_stop": (5, 30, "int"),
}


def indicators(df, n_rapido, n_lento, mult_atr, n_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida = close.rolling(n_rapido).mean()
    sma_lenta = close.rolling(n_lento).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_rapido = tr.rolling(n_rapido).mean()
    atr_lento = tr.rolling(n_lento).mean()

    stop_low = low.rolling(n_stop).min()

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["atr_rapido"] = atr_rapido
    out["atr_lento"] = atr_lento
    out["atr_ratio"] = atr_rapido / atr_lento
    out["stop_low"] = stop_low
    return out


def generate_signals(df, n_rapido, n_lento, mult_atr, n_stop):
    ind = indicators(df, n_rapido, n_lento, mult_atr, n_stop)
    close = df["close"]

    cond_a = close > ind["sma_lenta"]
    cond_b = ind["sma_rapida"] > ind["sma_lenta"]
    cond_c = ind["atr_rapido"] < (mult_atr * ind["atr_lento"])

    entries = (cond_a & cond_b & cond_c).fillna(False)

    exit_ma = close < ind["sma_rapida"]
    exit_stop = close < ind["stop_low"].shift(1)
    exits = (exit_ma | exit_stop).fillna(False)

    return entries, exits