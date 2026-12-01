import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ancla_n": (300, 1500, "int"),
    "comp_n": (20, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (0.2, 1.0, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, ancla_n, comp_n, umbral_z, salida_z, hold_max):
    n_aud_usd = np.log(df_a["close"])
    n_aud_jpy = np.log(df_b["close"])

    spread = n_aud_usd - n_aud_jpy

    media_ancla = spread.rolling(window=ancla_n, min_periods=ancla_n).mean()
    desv_ancla = spread.rolling(window=ancla_n, min_periods=ancla_n).std()

    z = (spread - media_ancla) / desv_ancla

    desv_comp = spread.rolling(window=comp_n, min_periods=comp_n).std()

    comprimido = desv_comp <= desv_ancla

    out = pd.DataFrame(index=df_a.index)
    out["n_aud_usd"] = n_aud_usd
    out["n_aud_jpy"] = n_aud_jpy
    out["spread"] = spread
    out["media_ancla"] = media_ancla
    out["desv_ancla"] = desv_ancla
    out["z"] = z
    out["desv_comp"] = desv_comp
    out["comprimido"] = comprimido
    return out


def generate_signals(df_a, df_b, ancla_n, comp_n, umbral_z, salida_z, hold_max):
    ind = indicators(df_a, df_b, ancla_n, comp_n, umbral_z, salida_z, hold_max)
    z = ind["z"]
    comprimido = ind["comprimido"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    comp_vals = comprimido.to_numpy()

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ci = comp_vals[i]

        if np.isnan(zi):
            continue

        if pos == 0:
            if ci and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif ci and zi > umbral_z:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            if abs(zi) <= salida_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if abs(zi) <= salida_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto