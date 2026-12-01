import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_entrada": (40, 80, "int"),
    "don_salida": (10, 35, "int"),
    "ma_filtro": (50, 150, "int"),
}


def indicators(df, don_entrada, don_salida, ma_filtro):
    close = df["close"]

    canal_alto_entrada = close.shift(1).rolling(don_entrada).max()
    canal_bajo_salida = close.shift(1).rolling(don_salida).min()
    sma_filtro = close.rolling(ma_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["canal_bajo_salida"] = canal_bajo_salida
    out["sma_filtro"] = sma_filtro
    return out


def generate_signals(df, don_entrada, don_salida, ma_filtro):
    close = df["close"]

    ind = indicators(df, don_entrada, don_salida, ma_filtro)
    canal_alto_entrada = ind["canal_alto_entrada"]
    canal_bajo_salida = ind["canal_bajo_salida"]
    sma_filtro = ind["sma_filtro"]

    entradas = (close > canal_alto_entrada) & (close > sma_filtro)
    salidas = (close < canal_bajo_salida) | (close < sma_filtro)

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas