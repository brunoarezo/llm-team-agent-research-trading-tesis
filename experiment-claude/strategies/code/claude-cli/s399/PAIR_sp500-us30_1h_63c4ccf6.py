import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_ventana": (60, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "hold_max": (20, 60, "int"),
}


def indicators(df_a, df_b, z_ventana, z_entrada, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=z_ventana, min_periods=z_ventana).mean()
    desv = log_ratio.rolling(window=z_ventana, min_periods=z_ventana).std()
    z_score = (log_ratio - media) / desv

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z_score"] = z_score
    return out


def generate_signals(df_a, df_b, z_ventana, z_entrada, hold_max):
    ind = indicators(df_a, df_b, z_ventana, z_entrada, hold_max)
    idx = ind.index
    z = ind["z_score"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    n = len(idx)

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= 0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto