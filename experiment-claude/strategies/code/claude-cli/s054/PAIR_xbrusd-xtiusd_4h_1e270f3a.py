import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 4.0, "float"),
    "ventana_estabilidad": (100, 400, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, ventana_estabilidad):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sd = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / sd

    sd_mediana = sd.rolling(window=ventana_estabilidad, min_periods=ventana_estabilidad).median()
    estable = sd <= (2.0 * sd_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sd"] = sd
    out["z"] = z
    out["sd_mediana"] = sd_mediana
    out["estable"] = estable
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, ventana_estabilidad):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, ventana_estabilidad)
    z = ind["z"]
    estable = ind["estable"].fillna(False)

    z_valid = z.notna()

    entradas_largo = z_valid & estable & (z < -umbral_z)
    entradas_corto = z_valid & estable & (z > umbral_z)

    # Excluir solapamientos (por seguridad, aunque los umbrales ya son excluyentes)
    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapado
    entradas_corto = entradas_corto & ~solapado

    salidas_largo = z_valid & ((z > -umbral_salida) | (z < -umbral_stop))
    salidas_corto = z_valid & ((z < umbral_salida) | (z > umbral_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto