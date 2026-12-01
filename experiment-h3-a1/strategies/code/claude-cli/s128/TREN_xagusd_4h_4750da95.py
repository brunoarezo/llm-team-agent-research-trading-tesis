import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (10, 60, "int"),
    "tendencia_n": (30, 150, "int"),
    "salida_n": (5, 40, "int"),
}


def indicators(df, canal_n, tendencia_n, salida_n):
    close = df["close"]

    canal_alto = close.shift(1).rolling(canal_n).max()
    canal_bajo_salida = close.shift(1).rolling(salida_n).min()
    media_tendencia = close.rolling(tendencia_n).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["canal_alto_entrada"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["media_tendencia"] = media_tendencia
    out["sobre_tendencia"] = close > media_tendencia
    return out


def generate_signals(df, canal_n, tendencia_n, salida_n):
    ind = indicators(df, canal_n, tendencia_n, salida_n)

    ruptura_alcista = ind["close"] > ind["canal_alto_entrada"]
    sobre_tendencia = ind["close"] > ind["media_tendencia"]
    entries = (ruptura_alcista & sobre_tendencia).fillna(False)

    ruptura_bajista = ind["close"] < ind["canal_bajo_salida"]
    bajo_tendencia = ind["close"] < ind["media_tendencia"]
    exits = (ruptura_bajista | bajo_tendencia).fillna(False)

    return entries, exits