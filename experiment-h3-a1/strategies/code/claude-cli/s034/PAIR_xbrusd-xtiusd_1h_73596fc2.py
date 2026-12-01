import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (30, 250, "int"),
    "z_entrada": (0.8, 2.5, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "max_barras": (20, 150, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_barras):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    df = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_barras):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_barras)
    z = ind["z"]
    idx = z.index
    n = len(z)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if en_largo:
            barras_en_posicion += 1
            if (abs(zi) < z_salida) or (abs(zi) > z_stop) or (barras_en_posicion >= max_barras):
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_posicion = 0

        elif en_corto:
            barras_en_posicion += 1
            if (abs(zi) < z_salida) or (abs(zi) > z_stop) or (barras_en_posicion >= max_barras):
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_posicion = 0

        else:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_posicion = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto