import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (15, 150, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "umbral_salida": (0.0, 0.8, "float"),
    "hold_max": (5, 40, "int"),
}


def _compute_zscore(df_a, df_b, ventana_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_index].sort_index()
    close_b = close_b.loc[common_index].sort_index()

    log_spread = np.log(close_a / close_b)
    media = log_spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desvio = log_spread.rolling(window=ventana_z, min_periods=ventana_z).std()

    zscore = (log_spread - media) / desvio.replace(0.0, np.nan)

    return log_spread, media, desvio, zscore


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    log_spread, media, desvio, zscore = _compute_zscore(df_a, df_b, ventana_z)

    out = pd.DataFrame(index=log_spread.index)
    out["log_spread"] = log_spread
    out["media_spread"] = media
    out["desvio_spread"] = desvio
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    _, _, _, zscore = _compute_zscore(df_a, df_b, ventana_z)

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    z_vals = zscore.values

    posicion = 0  # 0: sin posicion, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if z < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if z >= -umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if z <= umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto