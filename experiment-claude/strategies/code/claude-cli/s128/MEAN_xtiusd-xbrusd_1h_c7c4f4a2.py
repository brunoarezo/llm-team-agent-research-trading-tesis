import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "hold_max": (6, 72, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z_abs = z.abs()
    z_abs_prev = z_abs.shift(1)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_abs"] = z_abs
    out["z_abs_prev"] = z_abs_prev

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max)

    z = ind["z"]
    z_abs = ind["z_abs"]
    z_abs_prev = ind["z_abs_prev"]

    valid = z.notna() & z_abs_prev.notna()

    # el z ya se ha girado (dislocación empezando a corregir) respecto a la barra previa
    girando = z_abs < z_abs_prev

    entradas_largo = valid & girando & (z < -umbral_entrada_z)
    entradas_corto = valid & girando & (z > umbral_entrada_z)

    # exclusividad estricta entre señales
    entradas_largo = entradas_largo & ~entradas_corto

    salidas_por_z = z_abs < umbral_salida_z

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = z.index
    for i in range(n):
        pos = idx[i]

        if en_largo:
            barras_en_pos += 1
            salir = bool(salidas_por_z.iloc[i]) if not pd.isna(salidas_por_z.iloc[i]) else False
            if salir or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = bool(salidas_por_z.iloc[i]) if not pd.isna(salidas_por_z.iloc[i]) else False
            if salir or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if bool(entradas_largo.iloc[i]):
                en_largo = True
                barras_en_pos = 0
            elif bool(entradas_corto.iloc[i]):
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto