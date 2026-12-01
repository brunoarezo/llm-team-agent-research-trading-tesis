import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desviacion

    desviacion_mediana = desviacion.rolling(window=500, min_periods=ventana).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["desviacion_mediana"] = desviacion_mediana

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)

    zscore = ind["zscore"]
    desviacion = ind["desviacion"]
    desviacion_mediana = ind["desviacion_mediana"]

    valido = zscore.notna() & desviacion.notna() & desviacion_mediana.notna()
    amplitud_suficiente = desviacion > desviacion_mediana

    zscore_prev = zscore.shift(1)

    condicion_barata = valido & amplitud_suficiente & (zscore < -umbral_z)
    condicion_cara = valido & amplitud_suficiente & (zscore > umbral_z)

    entradas_largo = condicion_barata
    entradas_corto = condicion_cara

    cruce_hacia_media_desde_abajo = (zscore_prev < -umbral_salida) & (zscore >= -umbral_salida)
    cruce_hacia_media_desde_arriba = (zscore_prev > umbral_salida) & (zscore <= umbral_salida)

    n = len(zscore)
    salidas_largo = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    idx = zscore.index
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    salir_largo_cruce = cruce_hacia_media_desde_abajo.values
    salir_corto_cruce = cruce_hacia_media_desde_arriba.values
    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_posicion += 1
            if salir_largo_cruce[i] or barras_en_posicion >= hold_max:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_posicion = 0
        elif en_corto:
            barras_en_posicion += 1
            if salir_corto_cruce[i] or barras_en_posicion >= hold_max:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_posicion = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                entradas_largo_final[i] = True
                en_largo = True
                barras_en_posicion = 0
            elif entradas_corto_vals[i]:
                entradas_corto_final[i] = True
                en_corto = True
                barras_en_posicion = 0

    entradas_largo_out = pd.Series(entradas_largo_final, index=idx)
    entradas_corto_out = pd.Series(entradas_corto_final, index=idx)
    salidas_largo_out = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto_out = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out