import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "bb_n": (30, 90, "int"),
    "bb_k": (1.5, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_largo, bb_n, bb_k, hold_max):
    close = df["close"]

    ma_larga = close.rolling(ma_largo).mean()
    bb_media = close.rolling(bb_n).mean()
    bb_std = close.rolling(bb_n).std()
    bb_inferior = bb_media - bb_k * bb_std

    tendencia_alcista = close > ma_larga
    retroceso = close < bb_inferior

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["bb_media"] = bb_media
    out["bb_std"] = bb_std
    out["bb_inferior"] = bb_inferior
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["retroceso"] = retroceso.astype(float)
    return out


def generate_signals(df, ma_largo, bb_n, bb_k, hold_max):
    ind = indicators(df, ma_largo, bb_n, bb_k, hold_max)

    close = df["close"]
    tendencia_alcista = ind["tendencia_alcista"] > 0.5
    retroceso = ind["retroceso"] > 0.5

    entradas_raw = (tendencia_alcista & retroceso).fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas_raw.to_numpy()
    close_arr = close.to_numpy()
    bb_media_arr = ind["bb_media"].to_numpy()

    entradas_out = np.zeros(n, dtype=bool)
    salidas_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i]:
                entradas_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_media = (
                not np.isnan(bb_media_arr[i]) and close_arr[i] > bb_media_arr[i]
            )
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_media or salir_por_tiempo:
                salidas_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_out, index=df.index)
    salidas = pd.Series(salidas_out, index=df.index)

    return entradas, salidas