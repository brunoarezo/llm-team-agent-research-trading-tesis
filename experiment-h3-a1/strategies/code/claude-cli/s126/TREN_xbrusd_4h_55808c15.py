import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 60, "int"),
    "n_salida": (5, 40, "int"),
    "n_filtro": (20, 120, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_alto_entrada = high.rolling(n_entrada).max().shift(1)
    canal_bajo_salida = low.rolling(n_salida).min().shift(1)

    media_filtro = close.rolling(n_filtro).mean()
    lag_pendiente = max(int(n_filtro // 2), 1)
    media_filtro_pasada = media_filtro.shift(lag_pendiente)
    pendiente_media = media_filtro - media_filtro_pasada

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["canal_bajo_salida"] = canal_bajo_salida
    out["media_filtro"] = media_filtro
    out["pendiente_media"] = pendiente_media
    out["close"] = close
    return out


def generate_signals(df, n_entrada, n_salida, n_filtro):
    ind = indicators(df, n_entrada, n_salida, n_filtro)
    close = df["close"]

    ruptura_alcista = close > ind["canal_alto_entrada"]
    sobre_media = close > ind["media_filtro"]
    pendiente_positiva = ind["pendiente_media"] > 0

    entradas = ruptura_alcista & sobre_media & pendiente_positiva

    ruptura_bajista = close < ind["canal_bajo_salida"]
    cruce_bajo_media = close < ind["media_filtro"]

    salidas = ruptura_bajista | cruce_bajo_media

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas