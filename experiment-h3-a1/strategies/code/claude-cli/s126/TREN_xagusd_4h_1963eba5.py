import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (10, 60, "int"),
    "canal_salida": (5, 30, "int"),
    "ma_larga": (30, 200, "int"),
    "pendiente_n": (5, 40, "int"),
}


def indicators(df, canal_n, canal_salida, ma_larga, pendiente_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_superior = high.shift(1).rolling(canal_n).max()
    canal_inferior = low.shift(1).rolling(canal_salida).min()

    ma = close.rolling(ma_larga).mean()
    ma_prev = ma.shift(pendiente_n)
    pendiente_ma = ma - ma_prev

    out = pd.DataFrame(index=df.index)
    out["canal_superior"] = canal_superior
    out["canal_inferior"] = canal_inferior
    out["ma_larga"] = ma
    out["ma_prev"] = ma_prev
    out["pendiente_ma"] = pendiente_ma
    return out


def generate_signals(df, canal_n, canal_salida, ma_larga, pendiente_n):
    close = df["close"]
    ind = indicators(df, canal_n, canal_salida, ma_larga, pendiente_n)

    ruptura_alcista = close > ind["canal_superior"]
    sobre_media = close > ind["ma_larga"]
    pendiente_positiva = ind["pendiente_ma"] > 0

    entries = (ruptura_alcista & sobre_media & pendiente_positiva).fillna(False)

    ruptura_bajista = close < ind["canal_inferior"]
    bajo_media = close < ind["ma_larga"]

    exits = (ruptura_bajista | bajo_media).fillna(False)

    return entries, exits