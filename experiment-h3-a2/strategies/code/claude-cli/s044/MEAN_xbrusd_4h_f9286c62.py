import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo_media": (30, 90, "int"),
    "k_desviacion": (1.0, 3.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, periodo_media, k_desviacion, hold_max):
    close = df["close"]

    media = close.rolling(window=periodo_media, min_periods=periodo_media).mean()
    desv = close.rolling(window=periodo_media, min_periods=periodo_media).std()

    banda_inferior = media - k_desviacion * desv
    distancia_media = close - media

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desviacion"] = desv
    out["banda_inferior"] = banda_inferior
    out["distancia_media"] = distancia_media
    return out


def generate_signals(df, periodo_media, k_desviacion, hold_max):
    close = df["close"]

    ind = indicators(df, periodo_media, k_desviacion, hold_max)
    media = ind["media"]
    banda_inferior = ind["banda_inferior"]

    close_prev = close.shift(1)

    condicion_extrema = close < banda_inferior
    condicion_estabilizacion = close > close_prev

    entradas_brutas = condicion_extrema & condicion_estabilizacion
    entradas_brutas = entradas_brutas.fillna(False)

    salida_reversion = close > media
    salida_reversion = salida_reversion.fillna(False)

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    entradas_brutas_arr = entradas_brutas.to_numpy()
    salida_reversion_arr = salida_reversion.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entradas_brutas_arr[i]:
                entradas[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_reversion_arr[i] or barras_en_posicion >= hold_max:
                salidas[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas