import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "vol_lookback": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    ret_spread = spread.diff()
    vol_real = ret_spread.rolling(window=vol_lookback, min_periods=vol_lookback).std()
    # mediana expandida (solo con datos pasados/actuales, sin mirar al futuro)
    vol_mediana_exp = vol_real.expanding(min_periods=vol_lookback).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_real"] = vol_real
    out["vol_mediana_exp"] = vol_mediana_exp
    out["vol_activa"] = vol_real > vol_mediana_exp

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_lookback):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_lookback)

    z = ind["z"]
    vol_activa = ind["vol_activa"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    cond_largo_raw = z_valid & vol_activa & (z < -umbral_entrada)
    cond_corto_raw = z_valid & vol_activa & (z > umbral_entrada)
    cond_exit = z_valid & (z.abs() < umbral_salida)

    # Simulación secuencial de estado para respetar exclusividad,
    # tiempo máximo de holding y no usar información futura.
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    vol_vals = vol_activa.values
    z_valid_vals = z_valid.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not z_valid_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if vol_vals[i] and zi < -umbral_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_vals[i] and zi > umbral_entrada:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto