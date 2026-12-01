import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_ventana, z_entrada, z_salida, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.shift(1).rolling(window=z_ventana).mean()
    desvio = log_ratio.shift(1).rolling(window=z_ventana).std()

    z_score = (log_ratio - media) / desvio

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desvio"] = desvio
    out["z_score"] = z_score
    return out


def generate_signals(df_a, df_b, z_ventana, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_ventana, z_entrada, z_salida, z_stop, hold_max)
    z = ind["z_score"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi <= -z_entrada:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_entrada:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if zi >= -z_salida:
                salir = True
            elif zi <= -z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if zi <= z_salida:
                salir = True
            elif zi >= z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto