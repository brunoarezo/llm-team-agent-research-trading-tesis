import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 300, "int"),
    "z_entrada": (1.5, 3.5, "float"),
    "z_salida": (0.1, 1.2, "float"),
    "z_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = spread.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop)
    z = ind["z"]

    z_valido = z.notna()

    entradas_largo = z_valido & (z < -z_entrada)
    entradas_corto = z_valido & (z > z_entrada)

    salidas_largo = z_valido & ((z > -z_salida) | (z < -z_stop))
    salidas_corto = z_valido & ((z < z_salida) | (z > z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto