import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (30, 400, "int"),
    "umbral_entrada": (1.5, 3.5, "float"),
    "umbral_salida": (0.2, 1.5, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sd = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / sd

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sd"] = sd
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop)
    z = ind["z"]
    z_prev = z.shift(1)

    abs_z = z.abs()
    abs_z_prev = z_prev.abs()

    # Cruce hacia dentro de la zona de dislocación (entrada)
    cruce_abajo = (z <= -umbral_entrada) & (z_prev > -umbral_entrada)
    cruce_arriba = (z >= umbral_entrada) & (z_prev < umbral_entrada)

    # Filtrar dislocaciones ya extremas (más allá del stop) como entrada,
    # pues se consideran cambio de régimen, no oportunidad de reversión.
    entradas_largo = cruce_abajo & (abs_z < umbral_stop)
    entradas_corto = cruce_arriba & (abs_z < umbral_stop)

    # Salidas: retorno a la banda interior o ampliación excesiva (stop)
    salidas_largo = (abs_z <= umbral_salida) | (abs_z >= umbral_stop)
    salidas_corto = (abs_z <= umbral_salida) | (abs_z >= umbral_stop)

    valid = z.notna() & z_prev.notna()
    entradas_largo = entradas_largo & valid
    entradas_corto = entradas_corto & valid
    salidas_largo = salidas_largo & valid
    salidas_corto = salidas_corto & valid

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusión mutua entre entrada largo y entrada corto
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto