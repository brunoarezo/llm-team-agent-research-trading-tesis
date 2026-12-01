import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 120, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "range_mult": (1.2, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, range_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(lookback).mean()
    desvest = s.rolling(lookback).std()
    z = (s - media) / desvest

    r_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    r_b = (df_b["high"] - df_b["low"]) / df_b["close"]

    mediana_r_a = r_a.rolling(lookback).median()
    mediana_r_b = r_b.rolling(lookback).median()

    ratio_a = r_a / mediana_r_a
    ratio_b = r_b / mediana_r_b
    impulso = ratio_a.combine(ratio_b, max)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desvest"] = desvest
    out["z"] = z
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["mediana_r_a"] = mediana_r_a
    out["mediana_r_b"] = mediana_r_b
    out["impulso"] = impulso
    out["filtro_impulso"] = impulso >= range_mult

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, range_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, range_mult, hold_max)
    z = ind["z"]
    filtro = ind["filtro_impulso"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if fi and zi <= -z_entry:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fi and zi >= z_entry:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) <= z_exit or barras_en_posicion >= hold_max:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) <= z_exit or barras_en_posicion >= hold_max:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto