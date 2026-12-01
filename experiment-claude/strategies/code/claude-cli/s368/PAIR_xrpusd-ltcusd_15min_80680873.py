import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "barras_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_z_salida, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z_score = (log_ratio - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_log_ratio"] = media
    out["desv_log_ratio"] = desv
    out["z_score"] = z_score
    out["umbral_z"] = umbral_z
    out["umbral_z_salida"] = umbral_z_salida

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_z_salida, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_z_salida, barras_max)
    z = ind["z_score"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    # Señales crudas de entrada (excluyentes por construcción: no pueden
    # cumplirse simultáneamente z < -umbral y z > umbral)
    entrada_largo_raw = z_valid & (z < -umbral_z)
    entrada_corto_raw = z_valid & (z > umbral_z)

    z_vals = z.values
    entrada_largo_vals = entrada_largo_raw.values
    entrada_corto_vals = entrada_corto_raw.values

    pos = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    res_entradas_largo = np.zeros(n, dtype=bool)
    res_salidas_largo = np.zeros(n, dtype=bool)
    res_entradas_corto = np.zeros(n, dtype=bool)
    res_salidas_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        zv_valid = not math.isnan(zv) if zv is not None else False

        if pos == 1:
            barras_en_pos += 1
            salir = False
            if zv_valid and zv >= -umbral_z_salida:
                salir = True
            elif barras_en_pos >= barras_max:
                salir = True
            if salir:
                res_salidas_largo[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            salir = False
            if zv_valid and zv <= umbral_z_salida:
                salir = True
            elif barras_en_pos >= barras_max:
                salir = True
            if salir:
                res_salidas_corto[i] = True
                pos = 0
                barras_en_pos = 0

        if pos == 0:
            if entrada_largo_vals[i]:
                res_entradas_largo[i] = True
                pos = 1
                barras_en_pos = 0
            elif entrada_corto_vals[i]:
                res_entradas_corto[i] = True
                pos = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(res_entradas_largo, index=idx)
    salidas_largo = pd.Series(res_salidas_largo, index=idx)
    entradas_corto = pd.Series(res_entradas_corto, index=idx)
    salidas_corto = pd.Series(res_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto