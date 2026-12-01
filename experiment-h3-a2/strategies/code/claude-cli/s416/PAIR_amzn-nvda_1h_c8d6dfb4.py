import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_z": (10, 80, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vent_larga": (100, 450, "int"),
    "banda_deriva": (0.02, 0.12, "float"),
    "hold_max": (4, 16, "int"),
}


def indicators(df_a, df_b, vent_z, umbral_z, vent_larga, banda_deriva, hold_max):
    ratio = df_a["close"] / df_b["close"]

    media_corta = ratio.shift(1).rolling(vent_z).mean()
    desv_corta = ratio.shift(1).rolling(vent_z).std()
    z = (ratio - media_corta) / desv_corta

    media_larga = ratio.shift(1).rolling(vent_larga).mean()
    banda_sup = media_larga * (1 + banda_deriva)
    banda_inf = media_larga * (1 - banda_deriva)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_corta"] = media_corta
    out["desv_corta"] = desv_corta
    out["z"] = z
    out["media_larga"] = media_larga
    out["banda_sup"] = banda_sup
    out["banda_inf"] = banda_inf

    return out


def generate_signals(df_a, df_b, vent_z, umbral_z, vent_larga, banda_deriva, hold_max):
    ind = indicators(df_a, df_b, vent_z, umbral_z, vent_larga, banda_deriva, hold_max)

    z = ind["z"]
    ratio = ind["ratio"]
    media_larga = ind["media_larga"]
    banda_sup = ind["banda_sup"]
    banda_inf = ind["banda_inf"]

    valido = z.notna() & media_larga.notna()

    cond_barato = valido & (z < -umbral_z) & (ratio > banda_inf)
    cond_caro = valido & (z > umbral_z) & (ratio < banda_sup)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not math.isnan(zi) if zi is not None else False
        try:
            zi_valid = not np.isnan(zi)
        except TypeError:
            zi_valid = False

        if posicion == 0:
            if cond_barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruzo_cero = zi_valid and abs(zi) < 0.25
            agoto_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (cruzo_cero or agoto_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (cruzo_cero or agoto_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto