import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.2, 1.5, "float"),
    "disp_min": (0.5, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, disp_min, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a + log_b

    media = s.rolling(window=z_n, min_periods=z_n).mean()
    desv = s.rolling(window=z_n, min_periods=z_n).std()

    z = (s - media) / desv

    disp_n = z_n
    disp_mediana = desv.rolling(window=disp_n, min_periods=disp_n).median()
    disp_ratio = desv / disp_mediana

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["disp_mediana"] = disp_mediana
    out["disp_ratio"] = disp_ratio

    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, disp_min, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, disp_min, hold_max)
    z = ind["z"]
    disp_ratio = ind["disp_ratio"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    disp_vals = disp_ratio.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if math.isnan(zi) or math.isnan(di):
            continue

        if en_largo:
            barras_en_pos += 1
            if zi >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if zi <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        dispersion_valida = di > disp_min

        if dispersion_valida and zi < -z_entrada:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif dispersion_valida and zi > z_entrada:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto