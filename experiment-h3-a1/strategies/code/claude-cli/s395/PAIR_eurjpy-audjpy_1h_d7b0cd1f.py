import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 220, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean().shift(1)
    sigma = spread.rolling(window=ventana_z, min_periods=ventana_z).std().shift(1)
    spread_prev = spread.shift(1)

    z = (spread_prev - media) / sigma

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_media"] = media
    out["spread_sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max)
    z = ind["z"]
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) <= z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) <= z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto