import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop)
    z = ind["z"]
    z_prev = z.shift(1)

    valido = z.notna() & z_prev.notna()

    # Primer cruce del umbral: entrada solo cuando la barra previa no
    # estaba ya más allá del umbral (evita reentradas dentro del mismo tramo).
    entradas_largo = valido & (z < -umbral_z) & (z_prev >= -umbral_z)
    entradas_corto = valido & (z > umbral_z) & (z_prev <= umbral_z)

    # Salida por reversión hacia la mediana o por stop cuando el residuo
    # se convierte en deriva (deja de ser desequilibrio de ejecución).
    salidas_largo = valido & ((z > -umbral_salida) | (z < -umbral_stop))
    salidas_corto = valido & ((z < umbral_salida) | (z > umbral_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad mutua en la misma barra.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto