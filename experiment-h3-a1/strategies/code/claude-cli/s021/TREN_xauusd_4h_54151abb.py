import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (40, 160, "int"),
    "n_salida": (10, 60, "int"),
    "n_filtro": (30, 200, "int"),
    "usar_filtro": (0, 1, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro, usar_filtro):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_superior = high.rolling(n_entrada, min_periods=n_entrada).max().shift(1)
    canal_inferior = low.rolling(n_salida, min_periods=n_salida).min().shift(1)
    sma_filtro = close.rolling(n_filtro, min_periods=n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_superior"] = canal_superior
    out["canal_inferior"] = canal_inferior
    out["sma_filtro"] = sma_filtro
    out["distancia_ruptura"] = close - canal_superior
    out["distancia_salida"] = close - canal_inferior

    return out


def generate_signals(df, n_entrada, n_salida, n_filtro, usar_filtro):
    ind = indicators(df, n_entrada, n_salida, n_filtro, usar_filtro)
    close = df["close"]

    ruptura_alcista = close > ind["canal_superior"]

    if usar_filtro == 1:
        filtro_tendencia = close > ind["sma_filtro"]
        entradas = ruptura_alcista & filtro_tendencia
    else:
        entradas = ruptura_alcista

    salidas = close < ind["canal_inferior"]

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas