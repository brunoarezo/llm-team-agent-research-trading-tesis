import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (60, 400, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.1, 1.0, "float"),
    "k_stop": (3.0, 6.0, "float"),
    "hold_bars": (30, 300, "int"),
}


def indicators(df_a, df_b, n_z, k_entrada, k_salida, k_stop, hold_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=n_z, min_periods=n_z).mean().shift(1)
    desv = spread.rolling(window=n_z, min_periods=n_z).std().shift(1)

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_z, k_entrada, k_salida, k_stop, hold_bars):
    ind = indicators(df_a, df_b, n_z, k_entrada, k_salida, k_stop, hold_bars)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -k_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > k_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir = False
            if abs(zi) < k_salida:
                salir = True
            elif zi < -k_stop:
                salir = True
            elif barras_en_posicion >= hold_bars:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir = False
            if abs(zi) < k_salida:
                salir = True
            elif zi > k_stop:
                salir = True
            elif barras_en_posicion >= hold_bars:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto