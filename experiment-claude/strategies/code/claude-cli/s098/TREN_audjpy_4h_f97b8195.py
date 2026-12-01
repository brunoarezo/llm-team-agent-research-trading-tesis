import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_entrada": (35, 80, "int"),
    "canal_salida": (10, 40, "int"),
    "ma_filtro": (30, 150, "int"),
}


def indicators(df, canal_entrada, canal_salida, ma_filtro):
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)

    canal_alto = high_prev.rolling(window=canal_entrada, min_periods=canal_entrada).max()
    canal_bajo = low_prev.rolling(window=canal_salida, min_periods=canal_salida).min()
    media_filtro = df["close"].rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo
    out["media_filtro"] = media_filtro
    return out


def generate_signals(df, canal_entrada, canal_salida, ma_filtro):
    ind = indicators(df, canal_entrada, canal_salida, ma_filtro)

    entries = (df["close"] > ind["canal_alto_entrada"]) & (df["close"] > ind["media_filtro"])
    exits = df["close"] < ind["canal_bajo_salida"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits