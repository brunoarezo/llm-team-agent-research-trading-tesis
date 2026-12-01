import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    comunes = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[comunes].sort_index()
    close_b = close_b.loc[comunes].sort_index()

    # eurusd / (1/usdchf) = eurusd * usdchf  -> aproxima eurchf
    ratio = close_a * close_b
    log_ratio = np.log(ratio)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)

    return log_ratio, media, desv, zscore


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    log_ratio, media, desv, zscore = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media_movil"] = media
    out["desviacion_movil"] = desv
    out["zscore"] = zscore
    out["umbral_entrada"] = umbral_z_entrada
    out["umbral_salida"] = umbral_z_salida
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    _, _, _, zscore = _spread_zscore(df_a, df_b, ventana)

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi > -umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi < umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto