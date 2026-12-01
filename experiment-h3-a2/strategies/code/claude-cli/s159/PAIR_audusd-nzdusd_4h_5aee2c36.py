import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    z_prev = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z_prev

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)

    z = ind["z"]
    z_prev = ind["z_prev"]

    valido = z.notna() & z_prev.notna()

    cruce_abajo = valido & (z < -z_entrada) & (z_prev >= -z_entrada)
    cruce_arriba = valido & (z > z_entrada) & (z_prev <= z_entrada)

    entradas_largo = cruce_abajo & (~cruce_arriba)
    entradas_corto = cruce_arriba & (~cruce_abajo)

    condicion_salida_z = valido & (z.abs() < z_salida)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            salir = bool(condicion_salida_z.iloc[i]) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = bool(condicion_salida_z.iloc[i]) or (barras_en_pos >= hold_max)
            if salir:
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
        else:
            entradas_largo.iloc[i] = False
            entradas_corto.iloc[i] = False

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto