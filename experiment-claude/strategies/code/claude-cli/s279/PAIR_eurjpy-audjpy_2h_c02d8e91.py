import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_max": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    r = np.log(df_a["close"] / df_b["close"])
    media = r.rolling(ventana).mean()
    sigma = r.rolling(ventana).std()
    z = (r - media) / sigma
    return r, media, sigma, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_max, hold_max):
    r, media, sigma, z = _spread_stats(df_a, df_b, ventana)

    # volatilidad realizada de r en ventanas cortas vs su mediana de largo plazo
    ret_r = r.diff()
    vol_n = max(5, ventana // 4)
    vol_corta = ret_r.rolling(vol_n).std()
    vol_larga_mediana = vol_corta.rolling(ventana * 3).median()
    vol_ratio = vol_corta / vol_larga_mediana

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_corta"] = vol_corta
    out["vol_larga_mediana"] = vol_larga_mediana
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_max, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    filtro_vol = vol_ratio < vol_max

    barato = (z < -umbral_z) & filtro_vol
    caro = (z > umbral_z) & filtro_vol

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    barato_vals = barato.values
    caro_vals = caro.values

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto