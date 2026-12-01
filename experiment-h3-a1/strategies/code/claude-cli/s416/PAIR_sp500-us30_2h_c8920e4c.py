import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv

    desv_valida = desv > 0

    desv_min_hist = desv.rolling(window=ventana, min_periods=ventana).min()

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_valida"] = desv_valida
    out["desv_min_hist"] = desv_min_hist

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)

    z = ind["z"]
    desv = ind["desv"]
    desv_min_hist = ind["desv_min_hist"]

    filtro_desv = (desv > 0) & (desv >= desv_min_hist)

    valid = z.notna() & filtro_desv

    entradas_largo = valid & (z <= -z_entrada)
    entradas_corto = valid & (z >= z_entrada)

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    valid_vals = valid.values

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        es_valido = valid_vals[i]

        if en_largo:
            barras_en_pos += 1
            condicion_reversion = es_valido and (not np.isnan(zi)) and (zi >= -z_salida)
            condicion_tiempo = barras_en_pos >= hold_max
            if condicion_reversion or condicion_tiempo:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0

        elif en_corto:
            barras_en_pos += 1
            condicion_reversion = es_valido and (not np.isnan(zi)) and (zi <= z_salida)
            condicion_tiempo = barras_en_pos >= hold_max
            if condicion_reversion or condicion_tiempo:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if es_valido and (not np.isnan(zi)) and zi <= -z_entrada:
                en_largo = True
                barras_en_pos = 0
            elif es_valido and (not np.isnan(zi)) and zi >= z_entrada:
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(False, index=z.index)
    entradas_corto_final = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        es_valido = valid_vals[i]

        if not en_largo and not en_corto:
            if es_valido and (not np.isnan(zi)) and zi <= -z_entrada:
                entradas_largo_final.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif es_valido and (not np.isnan(zi)) and zi >= z_entrada:
                entradas_corto_final.iloc[i] = True
                en_corto = True
                barras_en_pos = 0
        elif en_largo:
            barras_en_pos += 1
            if salidas_largo.iloc[i]:
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salidas_corto.iloc[i]:
                en_corto = False
                barras_en_pos = 0

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto