import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mediana": (100, 400, "int"),
    "n_tendencia": (100, 400, "int"),
    "umbral_salida": (1.2, 2.5, "float"),
}


def indicators(df, n_mediana, n_tendencia, umbral_salida):
    volumen_mediana = df["volume"].rolling(window=n_mediana, min_periods=n_mediana).median()
    sma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    umbral_alto = volumen_mediana * umbral_salida

    out = pd.DataFrame(index=df.index)
    out["volumen_mediana"] = volumen_mediana
    out["sma_tendencia"] = sma_tendencia
    out["umbral_alto"] = umbral_alto
    out["ratio_volumen"] = df["volume"] / volumen_mediana
    out["tendencia_alcista"] = df["close"] > sma_tendencia
    return out


def generate_signals(df, n_mediana, n_tendencia, umbral_salida):
    ind = indicators(df, n_mediana, n_tendencia, umbral_salida)

    volumen_bajo = df["volume"] < ind["volumen_mediana"]
    tendencia_alcista = ind["tendencia_alcista"]

    entradas = volumen_bajo & tendencia_alcista

    volumen_alto = df["volume"] > ind["umbral_alto"]
    fin_tendencia = df["close"] < ind["sma_tendencia"]

    salidas = volumen_alto | fin_tendencia

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas