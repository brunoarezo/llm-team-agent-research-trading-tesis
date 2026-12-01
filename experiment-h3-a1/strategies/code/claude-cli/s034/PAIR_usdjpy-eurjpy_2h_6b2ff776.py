import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 600, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "z_stop": (2.5, 5.0, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    desv_segura = desv.replace(0.0, np.nan)
    zscore = (spread - media) / desv_segura

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop)
    z = ind["zscore"]
    z_prev = z.shift(1)

    entradas_largo = (z_prev >= -z_entrada) & (z < -z_entrada)
    entradas_corto = (z_prev <= z_entrada) & (z > z_entrada)

    salida_largo_media = (z_prev < -z_salida) & (z >= -z_salida)
    salida_largo_stop = (z_prev >= -z_stop) & (z < -z_stop)
    salidas_largo = salida_largo_media | salida_largo_stop

    salida_corto_media = (z_prev > z_salida) & (z <= z_salida)
    salida_corto_stop = (z_prev <= z_stop) & (z > z_stop)
    salidas_corto = salida_corto_media | salida_corto_stop

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto