import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["zscore"]
    n = len(z)

    z_prev = z.shift(1)

    entradas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    # Cruce hacia abajo de -z_entrada: spread barato -> largo spread
    cruce_bajista = (z < -z_entrada) & (z_prev >= -z_entrada)
    # Cruce hacia arriba de +z_entrada: spread caro -> corto spread
    cruce_alcista = (z > z_entrada) & (z_prev <= z_entrada)

    z_vals = z.values
    cruce_bajista_vals = cruce_bajista.values
    cruce_alcista_vals = cruce_alcista.values
    valid = (~z.isna()).values

    entradas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            zi = z_vals[i]
            if (zi >= -z_salida) or (barras_en_pos >= hold_max):
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            zi = z_vals[i]
            if (zi <= z_salida) or (barras_en_pos >= hold_max):
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cruce_bajista_vals[i]:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_alcista_vals[i]:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=z.index)
    entradas_corto = pd.Series(entradas_corto_vals, index=z.index)
    salidas_largo = pd.Series(salidas_largo_vals, index=z.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto