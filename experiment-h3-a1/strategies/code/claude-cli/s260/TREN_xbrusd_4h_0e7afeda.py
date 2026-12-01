import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (15, 60, "int"),
    "n_tendencia": (20, 100, "int"),
    "m_pend": (5, 40, "int"),
    "n_salida": (5, 40, "int"),
}


def indicators(df, n_canal, n_tendencia, m_pend, n_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_max_prev = high.rolling(n_canal).max().shift(1)
    canal_min_salida_prev = low.rolling(n_salida).min().shift(1)

    media_tendencia = close.rolling(n_tendencia).mean()
    media_tendencia_pasada = media_tendencia.shift(m_pend)
    pendiente_media = media_tendencia - media_tendencia_pasada

    out = pd.DataFrame(index=df.index)
    out["canal_max_prev"] = canal_max_prev
    out["canal_min_salida_prev"] = canal_min_salida_prev
    out["media_tendencia"] = media_tendencia
    out["pendiente_media"] = pendiente_media

    return out


def generate_signals(df, n_canal, n_tendencia, m_pend, n_salida):
    ind = indicators(df, n_canal, n_tendencia, m_pend, n_salida)
    close = df["close"]

    ruptura_alcista = close > ind["canal_max_prev"]
    sobre_tendencia = close > ind["media_tendencia"]
    tendencia_creciente = ind["pendiente_media"] > 0

    entries = ruptura_alcista & sobre_tendencia & tendencia_creciente
    entries = entries.fillna(False)

    ruptura_bajista = close < ind["canal_min_salida_prev"]
    bajo_tendencia = close < ind["media_tendencia"]

    exits = ruptura_bajista | bajo_tendencia
    exits = exits.fillna(False)

    return entries, exits