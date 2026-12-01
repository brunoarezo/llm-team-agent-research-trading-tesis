import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "umbral_z_stop": (2.5, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = spread.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z = (spread - media) / desv

    hora_utc = pd.Series(spread.index.hour, index=spread.index)
    en_horario = (hora_utc >= 8) & (hora_utc < 20)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_horario"] = en_horario
    out["umbral_z_entrada"] = umbral_z_entrada
    out["umbral_z_salida"] = umbral_z_salida
    out["umbral_z_stop"] = umbral_z_stop
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop)
    z = ind["z"]
    en_horario = ind["en_horario"]

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z_entrada) & en_horario & z_valido
    entradas_corto = (z > umbral_z_entrada) & en_horario & z_valido

    # Salida por reversión a la media o por ruptura de la relación (stop),
    # sin restricción horaria: si se rompe la lógica de arbitraje debe poder
    # cerrarse en cualquier momento.
    salidas_largo = ((z > -umbral_z_salida) | (z < -umbral_z_stop)) & z_valido
    salidas_corto = ((z < umbral_z_salida) | (z > umbral_z_stop)) & z_valido

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad estricta entre las cuatro señales en la misma barra.
    conflicto_entrada = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto_entrada
    entradas_corto = entradas_corto & ~conflicto_entrada

    entradas_corto_ajustada = entradas_corto & ~entradas_largo
    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto_ajustada

    return entradas_largo, salidas_largo, entradas_corto_ajustada, salidas_corto