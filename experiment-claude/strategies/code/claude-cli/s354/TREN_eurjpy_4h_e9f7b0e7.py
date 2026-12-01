import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal": (10, 60, "int"),
    "canal_salida": (5, 40, "int"),
    "ma_largo": (30, 150, "int"),
    "pendiente": (5, 40, "int"),
}


def indicators(df, canal, canal_salida, ma_largo, pendiente):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_max = high.rolling(canal).max().shift(1)
    canal_min_salida = low.rolling(canal_salida).min().shift(1)
    ma = close.rolling(ma_largo).mean()
    ma_prev = ma.shift(pendiente)
    ma_pendiente = ma - ma_prev

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["ma_largo"] = ma
    out["ma_prev"] = ma_prev
    out["ma_pendiente"] = ma_pendiente
    return out


def generate_signals(df, canal, canal_salida, ma_largo, pendiente):
    close = df["close"]
    ind = indicators(df, canal, canal_salida, ma_largo, pendiente)

    ruptura_alcista = close > ind["canal_max"]
    sobre_media = close > ind["ma_largo"]
    media_ascendente = ind["ma_pendiente"] > 0

    entries = (ruptura_alcista & sobre_media & media_ascendente).fillna(False)

    ruptura_bajista = close < ind["canal_min_salida"]
    perdida_media = close < ind["ma_largo"]

    exits = (ruptura_bajista | perdida_media).fillna(False)

    return entries, exits