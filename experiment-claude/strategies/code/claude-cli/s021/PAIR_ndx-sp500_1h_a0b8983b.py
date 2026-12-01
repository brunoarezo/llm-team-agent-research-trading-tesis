import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "z_entrada": (1.5, 3.0, "float"),
    "z_salida": (0.2, 1.2, "float"),
    "z_stop": (3.0, 5.5, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_spread.rolling(window=ventana, min_periods=ventana).std()

    z_score = (log_spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desv"] = desv
    out["z_score"] = z_score
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["z_stop"] = z_stop

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop)
    z = ind["z_score"]

    z_prev = z.shift(1)
    valido = z.notna() & z_prev.notna()

    # Entrada en largo del spread: estaba barato, cruza por debajo de -z_entrada
    entradas_largo = valido & (z < -z_entrada) & (z_prev >= -z_entrada)

    # Entrada en corto del spread: estaba caro, cruza por encima de +z_entrada
    entradas_corto = valido & (z > z_entrada) & (z_prev <= z_entrada)

    # Salida de largo: z vuelve hacia el centro cruzando -z_salida hacia arriba,
    # o el z_score empeora más allá de -z_stop (stop en dirección adversa)
    salida_largo_neutral = valido & (z > -z_salida) & (z_prev <= -z_salida)
    salida_largo_stop = valido & (z < -z_stop) & (z_prev >= -z_stop)
    salidas_largo = salida_largo_neutral | salida_largo_stop

    # Salida de corto: z vuelve hacia el centro cruzando +z_salida hacia abajo,
    # o el z_score empeora más allá de +z_stop
    salida_corto_neutral = valido & (z < z_salida) & (z_prev >= z_salida)
    salida_corto_stop = valido & (z > z_stop) & (z_prev <= z_stop)
    salidas_corto = salida_corto_neutral | salida_corto_stop

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad entre entrada largo y entrada corto
    conflicto_entradas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto_entradas
    entradas_corto = entradas_corto & ~conflicto_entradas

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto