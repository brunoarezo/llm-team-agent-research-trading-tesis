import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "acum_n": (5, 60, "int"),
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def _spread(df_a, df_b, acum_n):
    log_ret_a = np.log(df_a["close"]).diff()
    log_ret_b = np.log(df_b["close"]).diff()
    acum_a = log_ret_a.rolling(acum_n).sum()
    acum_b = log_ret_b.rolling(acum_n).sum()
    spread = acum_a - acum_b
    return spread


def indicators(df_a, df_b, acum_n, z_n, z_entrada, z_salida, hold_max):
    spread = _spread(df_a, df_b, acum_n)
    media = spread.rolling(z_n).mean()
    desv = spread.rolling(z_n).std()
    zscore = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, acum_n, z_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, acum_n, z_n, z_entrada, z_salida, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values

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
            if zi >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto