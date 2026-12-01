import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (6, 96, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Cruces de entrada: primer toque del umbral, no reentrada continua
    cruce_bajista = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_alcista = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    z_vals = z.values
    cruce_bajista_vals = cruce_bajista.values
    cruce_alcista_vals = cruce_alcista.values
    valid = ~np.isnan(z_vals)

    entradas_largo_v = np.zeros(n, dtype=bool)
    salidas_largo_v = np.zeros(n, dtype=bool)
    entradas_corto_v = np.zeros(n, dtype=bool)
    salidas_corto_v = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valid[i]:
            continue

        if posicion == 0:
            if cruce_bajista_vals[i]:
                entradas_largo_v[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruce_alcista_vals[i]:
                entradas_corto_v[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(z_vals[i]) < umbral_salida or barras_en_posicion >= max_barras:
                salidas_largo_v[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(z_vals[i]) < umbral_salida or barras_en_posicion >= max_barras:
                salidas_corto_v[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_v, index=idx)
    salidas_largo = pd.Series(salidas_largo_v, index=idx)
    entradas_corto = pd.Series(entradas_corto_v, index=idx)
    salidas_corto = pd.Series(salidas_corto_v, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto