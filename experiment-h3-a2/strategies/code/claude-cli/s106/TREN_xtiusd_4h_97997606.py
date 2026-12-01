import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "n_mult": (2, 5, "int"),
    "k": (0.5, 3.0, "float"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, n, n_mult, k, max_hold):
    close = df["close"]

    media_n = close.rolling(n).mean()
    media_larga = close.rolling(n * n_mult).mean()

    retornos = close.pct_change()
    desviacion = retornos.rolling(n).std()

    banda_superior = media_n + k * desviacion * close

    out = pd.DataFrame(index=df.index)
    out["media_n"] = media_n
    out["media_larga"] = media_larga
    out["desviacion"] = desviacion
    out["banda_superior"] = banda_superior
    out["tendencia_alcista"] = media_n > media_larga
    return out


def generate_signals(df, n, n_mult, k, max_hold):
    close = df["close"]
    ind = indicators(df, n, n_mult, k, max_hold)

    condicion_entrada = (close > ind["banda_superior"]) & ind["tendencia_alcista"]
    condicion_entrada = condicion_entrada.fillna(False)

    condicion_salida_media = (close < ind["media_n"]).fillna(False)

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    idx = df.index
    entrada_arr = condicion_entrada.to_numpy()
    salida_media_arr = condicion_salida_media.to_numpy()

    entradas_arr = np.zeros(len(idx), dtype=bool)
    salidas_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not en_posicion:
            if entrada_arr[i]:
                entradas_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_media_arr[i] or barras_en_posicion >= max_hold:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_arr, index=idx)
    salidas = pd.Series(salidas_arr, index=idx)

    return entradas, salidas