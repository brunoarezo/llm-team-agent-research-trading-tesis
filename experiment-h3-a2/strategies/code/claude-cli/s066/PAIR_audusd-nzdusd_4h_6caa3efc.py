import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "deriva_max": (1.0, 5.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_lookback, z_entrada, z_salida, deriva_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=n_lookback, min_periods=n_lookback).mean()
    desv = spread.rolling(window=n_lookback, min_periods=n_lookback).std()

    z = (spread - media) / desv.replace(0, np.nan)

    n_largo = max(int(n_lookback * 3), n_lookback + 1)
    media_larga = spread.rolling(window=n_largo, min_periods=n_largo).mean()
    desv_larga = spread.rolling(window=n_largo, min_periods=n_largo).std()

    media_larga_hace_n = media_larga.shift(n_lookback)
    deriva = (media_larga - media_larga_hace_n) / desv_larga.replace(0, np.nan)
    deriva_abs = deriva.abs()

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["media_larga"] = media_larga
    out["deriva_abs"] = deriva_abs

    return out


def generate_signals(df_a, df_b, n_lookback, z_entrada, z_salida, deriva_max, hold_max):
    ind = indicators(df_a, df_b, n_lookback, z_entrada, z_salida, deriva_max, hold_max)
    z = ind["z"]
    deriva_abs = ind["deriva_abs"]

    valido = z.notna() & deriva_abs.notna()
    filtro_deriva = deriva_abs <= deriva_max

    cond_largo = (z < -z_entrada) & filtro_deriva & valido
    cond_corto = (z > z_entrada) & filtro_deriva & valido
    cond_salida_zero = (z.abs() < z_salida) & valido

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_largo_vals = cond_largo.values
    cond_corto_vals = cond_corto.values
    cond_salida_vals = cond_salida_zero.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        if posicion == 0:
            if cond_largo_vals[i] and not cond_corto_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_vals[i] and not cond_largo_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salida_por_zero = cond_salida_vals[i]
            salida_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (salida_por_zero or salida_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (salida_por_zero or salida_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto