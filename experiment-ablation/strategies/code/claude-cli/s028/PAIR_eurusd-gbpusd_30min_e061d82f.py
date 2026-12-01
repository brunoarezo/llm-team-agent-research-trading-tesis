import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    hora = spread.index.hour + spread.index.minute / 60.0
    en_ventana_horaria = (hora >= 13.0) & (hora <= 19.0)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_ventana_horaria"] = en_ventana_horaria
    out["hora"] = hora

    return out


def generate_signals(df_a, df_b, ventana, umbral_z):
    ind = indicators(df_a, df_b, ventana, umbral_z)

    z = ind["z"]
    en_ventana = ind["en_ventana_horaria"]
    hora = ind["hora"]

    umbral_salida = 0.3
    umbral_stop = 3.0
    hora_cierre_forzado = 20.5  # 20:30 GMT

    z_valid = z.notna()

    entradas_largo = z_valid & en_ventana & (z < -umbral_z)
    entradas_corto = z_valid & en_ventana & (z > umbral_z)

    salidas_por_reversion = z_valid & (z.abs() < umbral_salida)
    salidas_por_stop = z_valid & (z.abs() > umbral_stop)
    salidas_por_hora = hora >= hora_cierre_forzado

    salidas_largo = salidas_por_reversion | salidas_por_stop | salidas_por_hora
    salidas_corto = salidas_por_reversion | salidas_por_stop | salidas_por_hora

    # Exclusividad estricta: una entrada nunca puede coincidir con una entrada
    # del lado contrario, ni con una salida de su propio lado en la misma barra.
    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto