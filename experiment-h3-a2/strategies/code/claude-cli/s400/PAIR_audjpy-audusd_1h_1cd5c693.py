import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 220, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 0.8, "float"),
    "hold_max": (6, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    norm_a = log_a - log_a.iloc[0]
    norm_b = log_b - log_b.iloc[0]

    spread = norm_a - norm_b

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desvio = spread.rolling(window=ventana_z, min_periods=ventana_z).std()

    zscore = (spread - media) / desvio.replace(0.0, np.nan)

    return idx, spread, media, desvio, zscore


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    idx, spread, media, desvio, zscore = _spread_zscore(df_a, df_b, ventana_z)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desvio_spread"] = desvio
    out["zscore"] = zscore
    out["umbral_z_sup"] = umbral_z
    out["umbral_z_inf"] = -umbral_z
    out["umbral_salida"] = umbral_salida

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    idx, spread, media, desvio, zscore = _spread_zscore(df_a, df_b, ventana_z)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            if posicion == 1:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if posicion == 0:
            if zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= umbral_z:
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