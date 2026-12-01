import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (2.5, 5.0, "float"),
    "mom_n": (2, 8, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, mom_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.ewm(span=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / sigma

    diff = spread.diff()
    caida_consecutiva = (diff < 0).rolling(window=mom_n, min_periods=mom_n).sum() == mom_n
    subida_consecutiva = (diff > 0).rolling(window=mom_n, min_periods=mom_n).sum() == mom_n

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["caida_consecutiva"] = caida_consecutiva
    out["subida_consecutiva"] = subida_consecutiva

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, mom_n):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, mom_n)

    z = ind["z"]
    z_prev = z.shift(1)

    caida_consecutiva = ind["caida_consecutiva"]
    subida_consecutiva = ind["subida_consecutiva"]

    valido = z.notna() & z_prev.notna()

    entradas_largo = valido & (z < -umbral_z) & caida_consecutiva.fillna(False)
    entradas_corto = valido & (z > umbral_z) & subida_consecutiva.fillna(False)

    # Exclusividad estricta entre entradas largo/corto
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    cruce_hacia_arriba = valido & (z_prev < 0) & (z >= 0)
    cruce_hacia_abajo = valido & (z_prev > 0) & (z <= 0)

    salidas_largo = valido & (cruce_hacia_arriba | (z < -umbral_salida_z))
    salidas_corto = valido & (cruce_hacia_abajo | (z > umbral_salida_z))

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto