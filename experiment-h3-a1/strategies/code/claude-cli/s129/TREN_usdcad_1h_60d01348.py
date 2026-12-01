import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (60, 170, "int"),
    "salida_n": (15, 60, "int"),
    "ma_n": (50, 300, "int"),
}


def indicators(df, canal_n, salida_n, ma_n):
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)

    canal_superior = high_prev.rolling(window=canal_n, min_periods=canal_n).max()
    canal_inferior_salida = low_prev.rolling(window=salida_n, min_periods=salida_n).min()
    media_movil = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_superior"] = canal_superior
    out["canal_inferior_salida"] = canal_inferior_salida
    out["media_movil"] = media_movil
    return out


def generate_signals(df, canal_n, salida_n, ma_n):
    ind = indicators(df, canal_n, salida_n, ma_n)

    ruptura_alcista = df["close"] > ind["canal_superior"]
    sobre_media = df["close"] > ind["media_movil"]

    entradas = (ruptura_alcista & sobre_media).fillna(False)

    ruptura_bajista = df["close"] < ind["canal_inferior_salida"]
    pierde_media = df["close"] < ind["media_movil"]

    salidas = (ruptura_bajista | pierde_media).fillna(False)

    return entradas, salidas