import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    out["umbral_stop"] = umbral_stop

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop)
    z = ind["z"]

    valido = z.notna()

    entradas_largo = valido & (z < -umbral_z)
    entradas_corto = valido & (z > umbral_z)

    salidas_por_reversion = valido & (z.abs() < umbral_salida)
    salidas_por_ruptura = valido & (z.abs() > umbral_stop)
    salidas = salidas_por_reversion | salidas_por_ruptura

    salidas_largo = salidas.copy()
    salidas_corto = salidas.copy()

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto