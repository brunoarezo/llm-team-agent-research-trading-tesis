import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (150, 450, "int"),
    "n_tendencia": (150, 450, "int"),
    "n_salida": (20, 100, "int"),
    "n_canal_salida": (20, 100, "int"),
}


def indicators(df, n_canal, n_tendencia, n_salida, n_canal_salida):
    close = df["close"]

    canal_alto = close.shift(1).rolling(window=n_canal, min_periods=n_canal).max()
    canal_bajo_salida = close.shift(1).rolling(window=n_canal_salida, min_periods=n_canal_salida).min()

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    sma_tendencia_pasada = sma_tendencia.shift(n_tendencia)

    sma_salida = close.rolling(window=n_salida, min_periods=n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["sma_tendencia"] = sma_tendencia
    out["sma_tendencia_pasada"] = sma_tendencia_pasada
    out["pendiente_tendencia"] = sma_tendencia - sma_tendencia_pasada
    out["sma_salida"] = sma_salida
    return out


def generate_signals(df, n_canal, n_tendencia, n_salida, n_canal_salida):
    ind = indicators(df, n_canal, n_tendencia, n_salida, n_canal_salida)
    close = df["close"]

    ruptura_alcista = close > ind["canal_alto"]
    tendencia_positiva = ind["sma_tendencia"] > ind["sma_tendencia_pasada"]

    entries = (ruptura_alcista & tendencia_positiva).fillna(False)

    salida_por_media = close < ind["sma_salida"]
    salida_por_canal = close < ind["canal_bajo_salida"]

    exits = (salida_por_media | salida_por_canal).fillna(False)

    return entries, exits