import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 100, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    desv_mediana = desv.rolling(window=200, min_periods=200).median()
    return spread, media, desv, z, desv_mediana


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    spread, media, desv, z, desv_mediana = _spread_zscore(df_a, df_b, ventana)
    vol_suficiente = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["desv_mediana_200"] = desv_mediana
    out["vol_suficiente"] = vol_suficiente
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    spread, media, desv, z, desv_mediana = _spread_zscore(df_a, df_b, ventana)
    vol_suficiente = (desv > desv_mediana).fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    vol_vals = vol_suficiente.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vi and zi < -umbral_entrada:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > umbral_entrada:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= max_barras:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= max_barras:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto