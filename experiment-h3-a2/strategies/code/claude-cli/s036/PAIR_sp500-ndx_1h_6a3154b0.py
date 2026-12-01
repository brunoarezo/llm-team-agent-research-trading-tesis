import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 240, "int"),
    "umbral_entrada": (1.2, 2.8, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "max_barras": (20, 120, "int"),
    "percentil_vol_max": (0.80, 0.97, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, percentil_vol_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ratio = log_a - log_b

    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv

    ventana_percentil = 500
    percentil_desv = desv.rolling(window=ventana_percentil, min_periods=ventana).quantile(
        percentil_vol_max
    )

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["percentil_desv"] = percentil_desv
    out["desv_extrema"] = desv > percentil_desv

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, percentil_vol_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, percentil_vol_max)

    z = ind["z"]
    desv_extrema = ind["desv_extrema"].fillna(True)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    extrema_vals = desv_extrema.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        extrema_i = bool(extrema_vals[i])

        if math.isnan(zi):
            continue

        if posicion == 0:
            valido_entrada = not extrema_i
            if valido_entrada and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido_entrada and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= max_barras:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= max_barras:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto