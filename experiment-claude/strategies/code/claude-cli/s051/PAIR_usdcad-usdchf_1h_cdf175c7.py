import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    hora = pd.Series(spread.index.hour, index=spread.index)
    en_sesion = (hora >= 14) & (hora < 20)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["en_sesion"] = en_sesion
    return out


def generate_signals(df_a, df_b, ventana, umbral_z):
    ind = indicators(df_a, df_b, ventana, umbral_z)
    z = ind["z"]
    en_sesion = ind["en_sesion"]

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z) & en_sesion & z_valido
    entradas_corto = (z > umbral_z) & en_sesion & z_valido

    salidas_umbral = (z.abs() < 0.4) & z_valido
    stop_ruptura = (z.abs() > 3.0) & z_valido

    salidas_largo = salidas_umbral | stop_ruptura
    salidas_corto = salidas_umbral | stop_ruptura

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto