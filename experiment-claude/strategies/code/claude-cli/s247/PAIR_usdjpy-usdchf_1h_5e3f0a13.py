import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    desv_mediana_250 = desv.rolling(window=250, min_periods=ventana).median()
    filtro_estable = desv <= desv_mediana_250

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_250"] = desv_mediana_250
    out["filtro_estable"] = filtro_estable

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)

    z = ind["z"]
    filtro_estable = ind["filtro_estable"]

    n = len(df_a)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    filtro_vals = filtro_estable.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if not np.isfinite(zi):
            if en_largo:
                barras_en_pos += 1
            elif en_corto:
                barras_en_pos += 1
            continue

        if en_largo:
            barras_en_pos += 1
            salir = (zi > -umbral_salida) or (barras_en_pos >= hold_max) or (zi < -umbral_stop)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (zi < umbral_salida) or (barras_en_pos >= hold_max) or (zi > umbral_stop)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if bool(fi) and (zi < -umbral_entrada):
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif bool(fi) and (zi > umbral_entrada):
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto