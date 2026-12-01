import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_rapida": (20, 80, "int"),
    "sma_lenta": (60, 200, "int"),
    "canal_n": (10, 60, "int"),
    "canal_salida": (5, 40, "int"),
}


def indicators(df, sma_rapida, sma_lenta, canal_n, canal_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida_val = close.rolling(sma_rapida).mean()
    sma_lenta_val = close.rolling(sma_lenta).mean()
    pendiente_alcista = sma_rapida_val > sma_lenta_val

    canal_max = high.rolling(canal_n).max().shift(1)
    canal_min = low.rolling(canal_salida).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida_val
    out["sma_lenta"] = sma_lenta_val
    out["pendiente_alcista"] = pendiente_alcista
    out["canal_max_entrada"] = canal_max
    out["canal_min_salida"] = canal_min

    return out


def generate_signals(df, sma_rapida, sma_lenta, canal_n, canal_salida):
    ind = indicators(df, sma_rapida, sma_lenta, canal_n, canal_salida)
    close = df["close"]

    ruptura_alcista = close > ind["canal_max_entrada"]
    entries = (ruptura_alcista & ind["pendiente_alcista"]).fillna(False)

    ruptura_bajista = close < ind["canal_min_salida"]
    cruce_bajista = ind["sma_rapida"] < ind["sma_lenta"]
    exits = (ruptura_bajista | cruce_bajista).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits