import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_larga": (100, 500, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "umbral_z_stop": (2.5, 5.0, "float"),
}


def indicators(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, umbral_z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    desv_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    min_vol = 0.5
    vol_ok = desv > (min_vol * desv_larga)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, umbral_z_stop):
    ind = indicators(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, umbral_z_stop)

    z = ind["z"]
    vol_ok = ind["vol_ok"]

    z_valid = z.notna() & vol_ok

    entradas_largo = z_valid & (z < -umbral_z_entrada)
    entradas_corto = z_valid & (z > umbral_z_entrada)

    salidas_largo = z.notna() & ((z > -umbral_z_salida) | (z < -umbral_z_stop))
    salidas_corto = z.notna() & ((z < umbral_z_salida) | (z > umbral_z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto