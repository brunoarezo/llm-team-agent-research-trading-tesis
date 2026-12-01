import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (15, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    zscore = (log_ratio - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max)
    zscore = ind["zscore"]

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    z_vals = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 1:
            barras_en_pos += 1
            if abs(z) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(z) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        else:
            if z < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto