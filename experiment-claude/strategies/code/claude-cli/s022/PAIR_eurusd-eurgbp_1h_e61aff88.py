import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (100, 500, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 0.8, "float"),
    "hold_max": (20, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    media_a = log_a.rolling(ventana, min_periods=ventana).mean()
    std_a = log_a.rolling(ventana, min_periods=ventana).std()
    media_b = log_b.rolling(ventana, min_periods=ventana).mean()
    std_b = log_b.rolling(ventana, min_periods=ventana).std()

    norm_a = (log_a - media_a) / std_a
    norm_b = (log_b - media_b) / std_b

    spread = norm_a - norm_b

    media_spread = spread.rolling(ventana, min_periods=ventana).mean()
    std_spread = spread.rolling(ventana, min_periods=ventana).std()

    zscore = (spread - media_spread) / std_spread

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["std_spread"] = std_spread
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto