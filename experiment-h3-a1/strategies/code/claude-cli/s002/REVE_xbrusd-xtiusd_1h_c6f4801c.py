import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.75, "float"),
    "max_bars": (24, 240, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    out["max_bars"] = max_bars
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_bars):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_bars)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    bars_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                bars_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                bars_en_pos = 0
        elif posicion == 1:
            bars_en_pos += 1
            if abs(zi) < umbral_salida or bars_en_pos >= max_bars:
                salidas_largo.iloc[i] = True
                posicion = 0
                bars_en_pos = 0
        elif posicion == -1:
            bars_en_pos += 1
            if abs(zi) < umbral_salida or bars_en_pos >= max_bars:
                salidas_corto.iloc[i] = True
                posicion = 0
                bars_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto