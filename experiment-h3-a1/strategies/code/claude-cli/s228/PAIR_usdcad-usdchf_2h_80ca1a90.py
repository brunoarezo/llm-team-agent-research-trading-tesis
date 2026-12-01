import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "stop_z": (0.5, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, stop_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion
    spread_prev = spread.shift(1)
    subiendo = spread > spread_prev
    bajando = spread < spread_prev

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["spread_prev"] = spread_prev
    out["subiendo"] = subiendo
    out["bajando"] = bajando
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, stop_z):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, stop_z)
    z = ind["z"]
    subiendo = ind["subiendo"]
    bajando = ind["bajando"]

    z_valido = z.notna()

    # Spread barato y ha dejado de caer -> largo del spread (comprar A, vender B)
    entradas_largo = z_valido & (z < -umbral_z) & subiendo
    # Spread caro y ha dejado de subir -> corto del spread (vender A, comprar B)
    entradas_corto = z_valido & (z > umbral_z) & bajando

    # Evitar solape simultáneo (por construcción son excluyentes, pero se refuerza)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    # Salidas: cruce de z por la banda de salida en torno a cero, o divergencia excesiva (stop)
    salidas_largo = z_valido & ((z >= -z_salida) | (z < -(umbral_z + stop_z)))
    salidas_corto = z_valido & ((z <= z_salida) | (z > (umbral_z + stop_z)))

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto