import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (15, 300, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "ventana_vol": (60, 300, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, ventana_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana_z).mean()
    desv = spread.rolling(ventana_z).std()

    z = (spread - media) / desv

    desv_mediana = desv.rolling(ventana_vol).median()
    vol_suficiente = desv > desv_mediana

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["vol_suficiente"] = vol_suficiente

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, ventana_vol, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, ventana_vol, hold_max)

    z = ind["z"]
    vol_suficiente = ind["vol_suficiente"].fillna(False)

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z) & vol_suficiente & z_valido
    entradas_corto = (z > umbral_z) & vol_suficiente & z_valido

    # Las entradas son mutuamente excluyentes por construcción (umbral_z > 0),
    # pero se fuerza explícitamente por seguridad.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = (z >= -umbral_salida) & z_valido
    salidas_corto = (z <= umbral_salida) & z_valido

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto