import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_tendencia": (20, 100, "int"),
    "n_pendiente": (5, 40, "int"),
    "n_salida": (5, 40, "int"),
}


def indicators(df, n_canal, n_tendencia, n_pendiente, n_salida):
    close = df["close"]

    canal_max_prev = close.shift(1).rolling(window=n_canal).max()
    sma_tendencia = close.rolling(window=n_tendencia).mean()
    sma_tendencia_prev = sma_tendencia.shift(n_pendiente)
    pendiente = sma_tendencia - sma_tendencia_prev

    sma_salida = close.rolling(window=n_salida).mean()
    salida_min_prev = close.shift(1).rolling(window=n_salida).min()

    out = pd.DataFrame(index=df.index)
    out["canal_max_prev"] = canal_max_prev
    out["sma_tendencia"] = sma_tendencia
    out["pendiente"] = pendiente
    out["sma_salida"] = sma_salida
    out["salida_min_prev"] = salida_min_prev
    return out


def generate_signals(df, n_canal, n_tendencia, n_pendiente, n_salida):
    close = df["close"]
    ind = indicators(df, n_canal, n_tendencia, n_pendiente, n_salida)

    ruptura_canal = close > ind["canal_max_prev"]
    sobre_tendencia = close > ind["sma_tendencia"]
    pendiente_positiva = ind["pendiente"] > 0

    entries = (ruptura_canal & sobre_tendencia & pendiente_positiva).fillna(False)

    salida_por_media = close < ind["sma_salida"]
    salida_por_minimo = close < ind["salida_min_prev"]

    exits = (salida_por_media | salida_por_minimo).fillna(False)

    return entries, exits