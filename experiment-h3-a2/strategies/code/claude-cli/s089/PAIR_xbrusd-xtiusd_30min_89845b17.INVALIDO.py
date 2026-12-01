import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_min": (0.0005, 0.01, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    d = log_a - log_b
    media = d.rolling(window=ventana, min_periods=ventana).mean()
    sigma = d.rolling(window=ventana, min_periods=ventana).std()
    z = (d - media) / sigma
    return d, media, sigma, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_min, hold_max):
    d, media, sigma, z = _spread_stats(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = d
    out["media_spread"] = media
    out["sigma_spread"] = sigma
    out["zscore"] = z
    out["vol_suficiente"] = sigma > vol_min
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_min, hold_max):
    d, media, sigma, z = _spread_stats(df_a, df_b, ventana)

    valido = z.notna() & sigma.notna()
    vol_ok = sigma > vol_min

    entradas_largo = valido & vol_ok & (z < -umbral_entrada)
    entradas_corto = valido & vol_ok & (z > umbral_entrada)

    # Aseguramos exclusividad (no deberían solaparse, pero por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    z_abs = z.abs()
    cruce_cero = valido & (z_abs < umbral_salida)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values
    cruce_arr = cruce_cero.values

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if cruce_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cruce_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0
        else:
            # ya hay posición abierta esta barra: no permitir nueva entrada simultánea
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto