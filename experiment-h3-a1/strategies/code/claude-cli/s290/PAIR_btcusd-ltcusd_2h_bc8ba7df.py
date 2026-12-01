import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "stop_z": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, z_salida, hold_max, stop_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (spread - media) / desv
    z = z.where(desv > 0)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, z_salida, hold_max, stop_z):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, z_salida, hold_max, stop_z)
    z = ind["z"]
    desv = ind["desv"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    valido = desv > 0

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values

    for i in range(n):
        zi = z_vals[i]
        vi = valido_vals[i]

        if not vi or math.isnan(zi):
            if pos != 0:
                barras_en_pos += 1
            continue

        if pos == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            salir = (zi >= -z_salida) or (barras_en_pos >= hold_max) or (abs(zi) >= stop_z)
            if salir:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            salir = (zi <= z_salida) or (barras_en_pos >= hold_max) or (abs(zi) >= stop_z)
            if salir:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto