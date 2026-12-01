import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_alto": (20, 80, "int"),
    "n_tendencia": (30, 120, "int"),
    "n_salida": (5, 40, "int"),
    "max_barras": (20, 200, "int"),
}


def indicators(df, n_alto, n_tendencia, n_salida, max_barras):
    close = df["close"]

    max_previo = close.shift(1).rolling(window=n_alto, min_periods=n_alto).max()
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    sma_salida = close.rolling(window=n_salida, min_periods=n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["max_previo"] = max_previo
    out["sma_tendencia"] = sma_tendencia
    out["sma_salida"] = sma_salida
    out["ruptura"] = close - max_previo
    out["dist_tendencia"] = close - sma_tendencia
    out["dist_salida"] = close - sma_salida
    return out


def generate_signals(df, n_alto, n_tendencia, n_salida, max_barras):
    close = df["close"]
    ind = indicators(df, n_alto, n_tendencia, n_salida, max_barras)

    condicion_entrada = (close > ind["max_previo"]) & (close > ind["sma_tendencia"])
    entries = condicion_entrada.fillna(False)

    condicion_salida_media = close < ind["sma_salida"]
    condicion_salida_media = condicion_salida_media.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if condicion_salida_media.iloc[i] or barras_en_posicion >= max_barras:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries.iloc[i]:
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits