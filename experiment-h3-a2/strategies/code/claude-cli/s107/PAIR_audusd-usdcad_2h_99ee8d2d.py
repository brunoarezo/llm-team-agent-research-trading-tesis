import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b_inv = -np.log(df_b["close"])
    spread = log_a + log_b_inv

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    return spread, media, desv, zscore


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    spread, media, desv, zscore = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = np.log(df_a["close"])
    out["log_b_inv"] = -np.log(df_b["close"])
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    spread, media, desv, zscore = _spread_zscore(df_a, df_b, ventana)
    n = len(zscore)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z = zscore.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if (en_largo or en_corto) else 0
            continue

        if en_largo:
            barras_en_pos += 1
            if zi >= -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if zi <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        if zi < -umbral_z:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif zi > umbral_z:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto