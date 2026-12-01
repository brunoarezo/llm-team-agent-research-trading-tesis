import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max_barras": (10, 300, "int"),
}


def _calcular_zscore(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desv_segura = desv.replace(0.0, np.nan)
    z = (s - media) / desv_segura

    return idx, s, media, desv, z


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max_barras):
    idx, s, media, desv, z = _calcular_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["spread_log"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max_barras):
    idx, s, media, desv, z = _calcular_zscore(df_a, df_b, ventana)
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if estado == 0:
            if zi < -z_entrada:
                estado = 1
                barras_en_posicion = 0
                entradas_largo.iloc[i] = True
            elif zi > z_entrada:
                estado = -1
                barras_en_posicion = 0
                entradas_corto.iloc[i] = True

        elif estado == 1:
            barras_en_posicion += 1
            if zi > -z_salida or barras_en_posicion >= hold_max_barras:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

        elif estado == -1:
            barras_en_posicion += 1
            if zi < z_salida or barras_en_posicion >= hold_max_barras:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto