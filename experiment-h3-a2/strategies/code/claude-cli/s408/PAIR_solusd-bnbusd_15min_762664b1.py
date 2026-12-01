import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 450, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 0.8, "float"),
    "hold_max": (5, 80, "int"),
    "z_stop": (1.2, 3.0, "float"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=n_z, min_periods=n_z).mean()
    desv = ratio.rolling(window=n_z, min_periods=n_z).std(ddof=0)

    z = (ratio - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["umbral_largo"] = -z_entrada
    out["umbral_corto"] = z_entrada
    out["umbral_salida"] = z_salida
    out["umbral_stop"] = z_entrada + z_stop

    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, hold_max, z_stop):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max, z_stop)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    umbral_stop = z_entrada + z_stop

    estado = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if estado == 1:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
            elif estado == -1:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0
            continue

        if estado == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            salir = (abs(zi) < z_salida) or (barras_en_pos >= hold_max) or (zi < -umbral_stop)
            if salir:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            salir = (abs(zi) < z_salida) or (barras_en_pos >= hold_max) or (zi > umbral_stop)
            if salir:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto