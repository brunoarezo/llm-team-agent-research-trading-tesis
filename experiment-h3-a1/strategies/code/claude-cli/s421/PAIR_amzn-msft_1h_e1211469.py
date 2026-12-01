import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_media": (20, 150, "int"),
    "umbral_z": (1.2, 3.5, "float"),
    "z_salida": (0.1, 1.2, "float"),
    "hold_max": (5, 40, "int"),
}


def _zscore(df_a, df_b, ventana_media):
    close_a = df_a["close"]
    close_b = df_b["close"]
    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_index].sort_index()
    close_b = close_b.loc[common_index].sort_index()

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana_media, min_periods=ventana_media).mean()
    desv = log_ratio.rolling(window=ventana_media, min_periods=ventana_media).std()

    z = (log_ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return log_ratio, media, desv, z


def indicators(df_a, df_b, ventana_media, umbral_z, z_salida, hold_max):
    log_ratio, media, desv, z = _zscore(df_a, df_b, ventana_media)

    # Todo se desplaza una barra para usar solo información cerrada y pasada.
    log_ratio_shift = log_ratio.shift(1)
    media_shift = media.shift(1)
    desv_shift = desv.shift(1)
    z_shift = z.shift(1)

    out = pd.DataFrame({
        "log_ratio": log_ratio_shift,
        "media": media_shift,
        "desv": desv_shift,
        "z": z_shift,
    })

    return out


def generate_signals(df_a, df_b, ventana_media, umbral_z, z_salida, hold_max):
    log_ratio, media, desv, z = _zscore(df_a, df_b, ventana_media)

    # Desplazamos una barra: la señal de la barra t se decide con información
    # disponible hasta la barra t-1 (cerrada).
    z_s = z.shift(1)

    idx = z_s.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z_s.to_numpy()

    estado = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            barras_en_posicion = barras_en_posicion + 1 if estado != 0 else 0
            continue

        if estado == 0:
            if zv < -umbral_z:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif zv > umbral_z:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if abs(zv) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if abs(zv) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto