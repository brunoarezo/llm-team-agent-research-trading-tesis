import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "min_lookback_dist": (3, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, min_lookback_dist):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    min_a = df_a["close"].rolling(window=min_lookback_dist, min_periods=min_lookback_dist).min()
    min_b = df_b["close"].rolling(window=min_lookback_dist, min_periods=min_lookback_dist).min()

    lejos_de_minimo_a = df_a["close"] > min_a
    lejos_de_minimo_b = df_b["close"] > min_b

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["min_a"] = min_a
    out["min_b"] = min_b
    out["lejos_de_minimo_a"] = lejos_de_minimo_a
    out["lejos_de_minimo_b"] = lejos_de_minimo_b

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, min_lookback_dist):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, min_lookback_dist)

    z = ind["z"]
    condicion_estructural = ind["lejos_de_minimo_a"] & ind["lejos_de_minimo_b"]
    z_valido = z.notna()

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    z_vals = z.values
    cond_vals = condicion_estructural.values
    valido_vals = z_valido.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if cond_vals[i] and zi <= -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_vals[i] and zi >= umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto