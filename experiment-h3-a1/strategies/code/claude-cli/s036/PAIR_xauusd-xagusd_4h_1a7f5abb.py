import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["umbral_pos"] = umbral_z
    out["umbral_neg"] = -umbral_z

    return out


def generate_signals(df_a, df_b, ventana, umbral_z):
    ind = indicators(df_a, df_b, ventana, umbral_z)
    z = ind["z"]

    z_prev = z.shift(1)

    barato = z < -umbral_z
    caro = z > umbral_z

    cruce_a_neutro_desde_arriba = (z_prev > 0) & (z <= 0)
    cruce_a_neutro_desde_abajo = (z_prev < 0) & (z >= 0)

    entradas_largo = barato.fillna(False)
    entradas_corto = caro.fillna(False)

    salidas_largo = cruce_a_neutro_desde_abajo.fillna(False)
    salidas_corto = cruce_a_neutro_desde_arriba.fillna(False)

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto