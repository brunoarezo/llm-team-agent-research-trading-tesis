import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entrada_win": (20, 120, "int"),
    "salida_win": (5, 60, "int"),
    "tendencia_win": (20, 150, "int"),
    "tendencia_lag": (5, 60, "int"),
}


def indicators(df, entrada_win, salida_win, tendencia_win, tendencia_lag):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_sup = high.shift(1).rolling(entrada_win).max()
    canal_inf = low.shift(1).rolling(salida_win).min()
    media_tendencia = close.rolling(tendencia_win).mean()
    media_tendencia_lag = media_tendencia.shift(tendencia_lag)
    pendiente = media_tendencia - media_tendencia_lag

    out = pd.DataFrame(index=df.index)
    out["canal_sup"] = canal_sup
    out["canal_inf"] = canal_inf
    out["media_tendencia"] = media_tendencia
    out["media_tendencia_lag"] = media_tendencia_lag
    out["pendiente"] = pendiente
    out["close"] = close
    return out


def generate_signals(df, entrada_win, salida_win, tendencia_win, tendencia_lag):
    ind = indicators(df, entrada_win, salida_win, tendencia_win, tendencia_lag)

    ruptura_alcista = ind["close"] > ind["canal_sup"]
    sobre_media = ind["close"] > ind["media_tendencia"]
    pendiente_positiva = ind["pendiente"] > 0

    entradas = ruptura_alcista & sobre_media & pendiente_positiva

    ruptura_bajista = ind["close"] < ind["canal_inf"]
    bajo_media = ind["close"] < ind["media_tendencia"]

    salidas = ruptura_bajista | bajo_media

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas