import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 80, "int"),
    "umbral_entrada": (1.2, 2.5, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "max_barras": (6, 24, "int"),
    "umbral_stop": (3.0, 4.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_stop)
    z = ind["z"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    # Excluir la primera barra de cada sesión (gap de apertura distorsiona el cociente).
    fechas = pd.Series(df_a.index.date, index=df_a.index)
    primera_barra_sesion = fechas.ne(fechas.shift(1))

    posicion = 0  # 1 = largo spread, -1 = corto spread, 0 = plano
    barras_en_pos = 0

    z_vals = z.to_numpy()
    primera_vals = primera_barra_sesion.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        es_primera = primera_vals[i]

        if np.isnan(zi):
            posicion = 0
            barras_en_pos = 0
            continue

        if posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= max_barras or abs(zi) >= umbral_stop:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= max_barras or abs(zi) >= umbral_stop:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and not es_primera:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto