import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "pct_dispersion": (10, 50, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, pct_dispersion, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desvio = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desvio

    # Percentil de la propia desviación móvil sobre una ventana de 250 barras,
    # calculado solo con información pasada (rolling expanding de rangos).
    ventana_percentil = 250
    percentil_desvio = desvio.rolling(window=ventana_percentil, min_periods=ventana).rank(pct=True)

    out = pd.DataFrame(index=r.index)
    out["log_ratio"] = r
    out["media_movil"] = media
    out["desvio_movil"] = desvio
    out["z_score"] = z
    out["percentil_desvio"] = percentil_desvio
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, pct_dispersion, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, pct_dispersion, hold_max)
    z = ind["z_score"]
    percentil_desvio = ind["percentil_desvio"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    filtro_dispersion = percentil_desvio > (pct_dispersion / 100.0)

    z_vals = z.values
    filtro_vals = filtro_dispersion.values

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if fi and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fi and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto