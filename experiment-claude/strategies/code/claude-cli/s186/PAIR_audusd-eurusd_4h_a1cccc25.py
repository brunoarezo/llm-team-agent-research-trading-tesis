import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z):
    ind = indicators(df_a, df_b, ventana, umbral_z)
    z = ind["z"]

    hold_max = ventana

    entradas_largo = (z < -umbral_z).fillna(False)
    entradas_corto = (z > umbral_z).fillna(False)

    z_out = umbral_z * 0.5
    cruce_media = (z.abs() < z_out).fillna(False)

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    z_values = z.values
    entradas_largo_values = entradas_largo.values
    entradas_corto_values = entradas_corto.values
    cruce_media_values = cruce_media.values

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(z_values[i]):
            continue

        if en_largo:
            barras_en_posicion += 1
            if cruce_media_values[i] or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_posicion = 0
        elif en_corto:
            barras_en_posicion += 1
            if cruce_media_values[i] or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_posicion = 0

        if not en_largo and not en_corto:
            if entradas_largo_values[i]:
                entradas_largo_arr[i] = True
                en_largo = True
                barras_en_posicion = 0
            elif entradas_corto_values[i]:
                entradas_corto_arr[i] = True
                en_corto = True
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto