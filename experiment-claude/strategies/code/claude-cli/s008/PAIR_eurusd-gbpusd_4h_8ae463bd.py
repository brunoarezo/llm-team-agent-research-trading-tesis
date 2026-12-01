import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "max_bars": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    desv_mediana = desv.rolling(100, min_periods=100).median()
    desv_ok = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["desv_ok"] = desv_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, max_bars):
    ind = indicators(df_a, df_b, ventana, umbral_z, max_bars)
    z = ind["z"]
    desv_ok = ind["desv_ok"].fillna(False)

    z_valid = z.notna()

    cond_barato = (z < -umbral_z) & desv_ok & z_valid
    cond_caro = (z > umbral_z) & desv_ok & z_valid

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_arr = z.to_numpy()
    cond_barato_arr = cond_barato.to_numpy()
    cond_caro_arr = cond_caro.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_arr[i]
        z_es_valido = not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            cruce_cero = z_es_valido and zi >= 0.0
            por_tiempo = barras_en_pos >= max_bars
            if cruce_cero or por_tiempo:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            cruce_cero = z_es_valido and zi <= 0.0
            por_tiempo = barras_en_pos >= max_bars
            if cruce_cero or por_tiempo:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if cond_barato_arr[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif cond_caro_arr[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto