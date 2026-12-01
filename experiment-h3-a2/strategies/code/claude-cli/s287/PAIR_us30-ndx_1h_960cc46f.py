import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.5, "float"),
    "umbral_z_stop": (2.5, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z_prev = z.shift(1)
    z_abs = z.abs()
    z_abs_prev = z_prev.abs()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    out["z_abs"] = z_abs
    out["z_abs_prev"] = z_abs_prev
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop)

    z = ind["z"]
    z_abs = ind["z_abs"]
    z_abs_prev = ind["z_abs_prev"]

    valid = z.notna() & z_abs_prev.notna()
    extendiendo = z_abs > z_abs_prev

    entradas_largo = valid & extendiendo & (z < -umbral_z_entrada)
    entradas_corto = valid & extendiendo & (z > umbral_z_entrada)

    salidas_largo = z.notna() & ((z_abs < umbral_z_salida) | (z_abs > umbral_z_stop))
    salidas_corto = salidas_largo.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto