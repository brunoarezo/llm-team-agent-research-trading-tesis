import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    return common_idx, r, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    common_idx, r, media, desv, z = _spread_stats(df_a, df_b, ventana)

    out = pd.DataFrame(index=common_idx)
    out["spread"] = r
    out["media"] = media
    out["desviacion"] = desv
    out["zscore"] = z
    out["umbral_entrada_sup"] = umbral_z
    out["umbral_entrada_inf"] = -umbral_z
    out["umbral_salida_sup"] = umbral_salida
    out["umbral_salida_inf"] = -umbral_salida

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    common_idx, r, media, desv, z = _spread_stats(df_a, df_b, ventana)

    n = len(common_idx)
    entradas_largo = pd.Series(False, index=common_idx)
    salidas_largo = pd.Series(False, index=common_idx)
    entradas_corto = pd.Series(False, index=common_idx)
    salidas_corto = pd.Series(False, index=common_idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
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
            if zi > -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto