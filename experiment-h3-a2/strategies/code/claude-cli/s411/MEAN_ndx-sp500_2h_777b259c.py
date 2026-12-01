import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 0.8, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_window, min_periods=z_window).mean()
    desvio = spread.rolling(window=z_window, min_periods=z_window).std()
    z = (spread - media) / desvio

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_window, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi <= -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto