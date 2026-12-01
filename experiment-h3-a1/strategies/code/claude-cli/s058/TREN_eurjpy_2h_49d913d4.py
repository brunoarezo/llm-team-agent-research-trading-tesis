import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (30, 100, "int"),
    "ma_n": (30, 150, "int"),
    "salida_n": (5, 30, "int"),
}


def indicators(df, canal_n, ma_n, salida_n):
    close = df["close"]

    canal_max = close.shift(1).rolling(window=canal_n, min_periods=canal_n).max()
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    salida_min = close.shift(1).rolling(window=salida_n, min_periods=salida_n).min()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["ma"] = ma
    out["salida_min"] = salida_min
    out["close"] = close
    return out


def generate_signals(df, canal_n, ma_n, salida_n):
    ind = indicators(df, canal_n, ma_n, salida_n)
    close = ind["close"]

    entries = (close > ind["canal_max"]) & (close > ind["ma"])
    exits = (close < ind["salida_min"]) | (close < ind["ma"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits