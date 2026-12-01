import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_canal": (10, 60, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "ventana_salida": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ventana_canal, mult_vol, ventana_salida, hold_max):
    high_prev = df["high"].shift(1)
    canal_max = high_prev.rolling(window=ventana_canal, min_periods=ventana_canal).max()

    low_prev = df["low"].shift(1)
    canal_min = low_prev.rolling(window=ventana_salida, min_periods=ventana_salida).min()

    vol_media = df["volume"].rolling(window=50, min_periods=50).mean().shift(1)
    vol_ratio = df["volume"] / vol_media

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min"] = canal_min
    out["vol_media_50"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["ruptura_alcista"] = df["close"] > canal_max
    out["confirmacion_vol"] = vol_ratio > mult_vol
    return out


def generate_signals(df, ventana_canal, mult_vol, ventana_salida, hold_max):
    ind = indicators(df, ventana_canal, mult_vol, ventana_salida, hold_max)

    entradas_raw = (ind["ruptura_alcista"] & ind["confirmacion_vol"]).fillna(False)
    salida_canal = (df["close"] < ind["canal_min"]).fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas_raw.to_numpy()
    salida_canal_arr = salida_canal.to_numpy()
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
            if salida_canal_arr[i] or barras_en_posicion >= hold_max:
                salidas_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_out, index=df.index)
    salidas = pd.Series(salidas_out, index=df.index)

    return entradas, salidas