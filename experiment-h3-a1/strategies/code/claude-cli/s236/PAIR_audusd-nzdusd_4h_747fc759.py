import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (40, 300, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = ratio.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    z = (ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi <= -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto