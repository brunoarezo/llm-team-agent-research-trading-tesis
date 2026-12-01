import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}

def indicators(df_a, df_b, ventana, umbral_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion.replace(0, np.nan)

    salida_umbral = 0.3
    corte_riesgo = 4.0

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["salida_umbral"] = salida_umbral
    out["corte_riesgo"] = corte_riesgo

    return out


def generate_signals(df_a, df_b, ventana, umbral_z):
    ind = indicators(df_a, df_b, ventana, umbral_z)
    z = ind["z"]

    salida_umbral = 0.3
    corte_riesgo = 4.0
    max_barras = 96

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) <= salida_umbral:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif abs(zi) > corte_riesgo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif barras_en_posicion >= max_barras:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) <= salida_umbral:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif abs(zi) > corte_riesgo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif barras_en_posicion >= max_barras:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto