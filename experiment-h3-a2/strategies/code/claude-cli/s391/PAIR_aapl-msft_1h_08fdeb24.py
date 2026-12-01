import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.5, 3.5, "float"),
    "z_salida": (0.0, 0.75, "float"),
    "hold_max": (5, 40, "int"),
    "min_dispersion": (0.6, 1.4, "float"),
}


def _spread_stats(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    log_a = np.log(df_a.loc[idx, "close"])
    log_b = np.log(df_b.loc[idx, "close"])
    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv
    mediana_desv = desv.rolling(ventana * 4).median()
    return idx, spread, media, desv, z, mediana_desv


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, min_dispersion):
    idx, spread, media, desv, z, mediana_desv = _spread_stats(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["dispersion_ok"] = desv > (mediana_desv * min_dispersion)
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, min_dispersion):
    idx, spread, media, desv, z, mediana_desv = _spread_stats(df_a, df_b, ventana)

    dispersion_ok = desv > (mediana_desv * min_dispersion)
    valid = z.notna() & dispersion_ok.notna() & dispersion_ok

    barato = valid & (z < -z_entrada)
    caro = valid & (z > z_entrada)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    barato_vals = barato.values
    caro_vals = caro.values
    n = len(idx)

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        z_i = z_vals[i]

        if en_posicion == 1:
            barras_en_posicion += 1
            salir = (not np.isnan(z_i) and abs(z_i) < z_salida) or (barras_en_posicion >= hold_max)
            if salir:
                salidas_largo_vals[i] = True
                en_posicion = 0
                barras_en_posicion = 0
        elif en_posicion == -1:
            barras_en_posicion += 1
            salir = (not np.isnan(z_i) and abs(z_i) < z_salida) or (barras_en_posicion >= hold_max)
            if salir:
                salidas_corto_vals[i] = True
                en_posicion = 0
                barras_en_posicion = 0

        if en_posicion == 0:
            if barato_vals[i]:
                entradas_largo_vals[i] = True
                en_posicion = 1
                barras_en_posicion = 0
            elif caro_vals[i]:
                entradas_corto_vals[i] = True
                en_posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto