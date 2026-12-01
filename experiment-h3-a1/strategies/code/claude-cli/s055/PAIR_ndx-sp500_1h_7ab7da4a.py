import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
}


def _sesion_regular_eeuu(index):
    minutos = index.hour * 60 + index.minute
    inicio = 9 * 60 + 30
    fin = 16 * 60
    return (minutos >= inicio) & (minutos <= fin) & (index.dayofweek < 5)


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    en_sesion = _sesion_regular_eeuu(df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_sesion"] = en_sesion

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop)
    z = ind["z"]
    en_sesion = ind["en_sesion"]
    valido = z.notna()

    entradas_largo = (z < -umbral_z) & en_sesion & valido
    entradas_corto = (z > umbral_z) & en_sesion & valido

    salidas_largo = ((z > -umbral_salida) | (z < -umbral_stop)) & valido
    salidas_corto = ((z < umbral_salida) | (z > umbral_stop)) & valido

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto