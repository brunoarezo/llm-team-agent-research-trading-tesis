import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "min_sigma": (0.0005, 0.02, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, min_sigma, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["min_sigma"] = min_sigma
    out["umbral_z"] = umbral_z
    out["umbral_salida_z"] = umbral_salida_z
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, min_sigma, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, min_sigma, hold_max)

    z = ind["z"]
    desv = ind["desv"]

    valido = z.notna() & desv.notna()
    amplitud_ok = desv > min_sigma

    barato = valido & amplitud_ok & (z < -umbral_z)
    caro = valido & amplitud_ok & (z > umbral_z)

    entradas_largo = barato
    entradas_corto = caro

    dentro_banda = valido & (z.abs() < umbral_salida_z)

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = z.index
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    dentro_banda_vals = dentro_banda.values
    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if dentro_banda_vals[i] or barras_en_pos >= hold_max:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if dentro_banda_vals[i] or barras_en_pos >= hold_max:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    entradas_largo_final = entradas_largo & ~entradas_corto
    entradas_corto_final = entradas_corto & ~entradas_largo

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto