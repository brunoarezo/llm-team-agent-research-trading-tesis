import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hora_viernes": (10, 20, "int"),
    "hold_max": (4, 48, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hora_viernes, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvest = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desvest.replace(0.0, np.nan)

    idx = df_a.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    es_viernes_tarde = (dow == 4) & (hour >= hora_viernes)
    es_lunes = dow == 0
    ventana_horaria = es_viernes_tarde | es_lunes

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desvest_spread"] = desvest
    out["z"] = z
    out["ventana_horaria"] = ventana_horaria

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hora_viernes, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hora_viernes, hold_max)

    z = ind["z"]
    ventana_horaria = ind["ventana_horaria"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    ventana_vals = ventana_horaria.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = ventana_vals[i]

        if np.isnan(zi):
            if en_largo:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            elif en_corto:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        if en_largo or en_corto:
            barras_en_pos += 1

        quiere_salir = abs(zi) < umbral_salida or barras_en_pos >= hold_max

        if en_largo:
            if quiere_salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            if quiere_salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        if vi:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto