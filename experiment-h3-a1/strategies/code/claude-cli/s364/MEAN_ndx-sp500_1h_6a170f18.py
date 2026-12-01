import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
    "d": (1.5, 5.0, "float"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max, d):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_b / close_a)

    media = r.rolling(window=z_n, min_periods=z_n).mean()
    desv = r.rolling(window=z_n, min_periods=z_n).std()

    z = (r - media) / desv

    desv_mediana = desv.rolling(window=3 * z_n, min_periods=3 * z_n).median()
    ratio_desv = desv / desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["ratio_desv"] = ratio_desv

    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, hold_max, d):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max, d)
    z = ind["z"]
    ratio_desv = ind["ratio_desv"]

    n = len(df_a)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    estacionario = (ratio_desv <= d)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    estacionario_vals = estacionario.values

    for i in range(n):
        zi = z_vals[i]
        est_i = estacionario_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if est_i:
                if zi < -z_entry:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > z_entry:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi > -z_exit or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi < z_exit or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto