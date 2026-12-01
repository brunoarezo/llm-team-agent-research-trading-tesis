import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (40, 140, "int"),
    "filtro_n": (30, 150, "int"),
    "salida_n": (10, 60, "int"),
}


def indicators(df, donchian_n, filtro_n, salida_n):
    close = df["close"]

    canal_alto = close.shift(1).rolling(donchian_n).max()
    canal_bajo_salida = close.shift(1).rolling(salida_n).min()
    sma_filtro = close.rolling(filtro_n).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["canal_alto_entrada"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["sma_filtro"] = sma_filtro
    out["tendencia_alcista"] = close > sma_filtro
    out["ruptura_alcista"] = close > canal_alto

    return out


def generate_signals(df, donchian_n, filtro_n, salida_n):
    ind = indicators(df, donchian_n, filtro_n, salida_n)

    entradas = (ind["ruptura_alcista"] & ind["tendencia_alcista"]).fillna(False)

    salidas = (
        (ind["close"] < ind["canal_bajo_salida"]) | (ind["close"] < ind["sma_filtro"])
    ).fillna(False)

    return entradas, salidas