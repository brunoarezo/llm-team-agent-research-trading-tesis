import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_max": (3.0, 6.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_ent, z_max, hold_max):
    df = pd.DataFrame(index=df_a.index.intersection(df_b.index)).sort_index()

    close_a = df_a["close"].reindex(df.index)
    close_b = df_b["close"].reindex(df.index)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    df["log_a"] = log_a
    df["log_b"] = log_b
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z

    return df


def generate_signals(df_a, df_b, ventana, z_ent, z_max, hold_max):
    ind = indicators(df_a, df_b, ventana, z_ent, z_max, hold_max)
    idx = ind.index
    z = ind["z"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    n = len(idx)

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if zi < -z_ent and abs(zi) < z_max:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_ent and abs(zi) < z_max:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= 0 or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= 0 or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto