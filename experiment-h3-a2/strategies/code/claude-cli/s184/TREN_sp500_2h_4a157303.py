import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 80, "int"),
    "n_salida": (5, 40, "int"),
    "n_filtro": (20, 120, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro):
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)

    canal_superior = high_prev.rolling(window=n_entrada, min_periods=n_entrada).max()
    canal_inferior = low_prev.rolling(window=n_salida, min_periods=n_salida).min()
    media_filtro = df["close"].rolling(window=n_filtro, min_periods=n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_superior"] = canal_superior
    out["canal_inferior"] = canal_inferior
    out["media_filtro"] = media_filtro
    return out


def generate_signals(df, n_entrada, n_salida, n_filtro):
    ind = indicators(df, n_entrada, n_salida, n_filtro)

    entradas = (df["close"] > ind["canal_superior"]) & (df["close"] > ind["media_filtro"])
    salidas = df["close"] < ind["canal_inferior"]

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas