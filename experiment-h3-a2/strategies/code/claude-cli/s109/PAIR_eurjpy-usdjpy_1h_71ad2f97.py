import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Spread en log-ratio entre las dos patas (eurjpy = A, usdjpy = B)
    s = np.log(close_a) - np.log(close_b)

    # Ancla robusta: mediana móvil del spread (no una media, evita anclar
    # a un nivel no estacionario cuando el yen tiene deriva de fondo).
    m = s.rolling(window=ventana, min_periods=ventana).median()

    # Escala robusta: mediana del rango absoluto barra-a-barra del spread.
    rango_abs = s.diff().abs()
    r = rango_abs.rolling(window=ventana, min_periods=ventana).median()

    denom = r * math.sqrt(ventana)
    d = (s - m) / denom.replace(0.0, np.nan)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["mediana"] = m
    out["rango_mediano"] = r
    out["d"] = d
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max)
    d = ind["d"]
    n = len(d)

    entradas_largo = pd.Series(False, index=d.index)
    salidas_largo = pd.Series(False, index=d.index)
    entradas_corto = pd.Series(False, index=d.index)
    salidas_corto = pd.Series(False, index=d.index)

    d_vals = d.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        val = d_vals[i]
        if np.isnan(val):
            continue

        if posicion == 0:
            if val < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif val > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if val >= 0.0 or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if val <= 0.0 or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto