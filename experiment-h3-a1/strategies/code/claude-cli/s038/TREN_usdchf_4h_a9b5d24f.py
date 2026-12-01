import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ruptura": (10, 80, "int"),
    "n_rapida": (5, 40, "int"),
    "n_lenta": (30, 150, "int"),
    "n_salida": (5, 50, "int"),
}

def indicators(df, n_ruptura, n_rapida, n_lenta, n_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    max_ruptura = high.rolling(n_ruptura).max().shift(1)
    min_salida = low.rolling(n_salida).min().shift(1)
    sma_rapida = close.rolling(n_rapida).mean()
    sma_lenta = close.rolling(n_lenta).mean()

    out = pd.DataFrame(index=df.index)
    out["max_ruptura"] = max_ruptura
    out["min_salida"] = min_salida
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["deriva_alcista"] = sma_rapida > sma_lenta
    return out


def generate_signals(df, n_ruptura, n_rapida, n_lenta, n_salida):
    ind = indicators(df, n_ruptura, n_rapida, n_lenta, n_salida)
    close = df["close"]

    entries = (close > ind["max_ruptura"]) & ind["deriva_alcista"]

    cruce_bajista = (ind["sma_rapida"] < ind["sma_lenta"]) & (
        ind["sma_rapida"].shift(1) >= ind["sma_lenta"].shift(1)
    )
    ruptura_bajista = close < ind["min_salida"]

    exits = ruptura_bajista | cruce_bajista

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits