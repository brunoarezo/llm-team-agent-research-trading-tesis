import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "barras_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, ventana_z, umbral_z, barras_max):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    cum_a = ret_a.rolling(ventana).sum()
    cum_b = ret_b.rolling(ventana).sum()

    spread = cum_a - cum_b

    media = spread.rolling(ventana_z).mean()
    desvio = spread.rolling(ventana_z).std()

    zscore = (spread - media) / desvio.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["cum_a"] = cum_a
    out["cum_b"] = cum_b
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, ventana, ventana_z, umbral_z, barras_max):
    ind = indicators(df_a, df_b, ventana, ventana_z, umbral_z, barras_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_prev = z.shift(1)

    # Señales crudas de entrada: cruce hacia zonas extremas
    cruce_bajo_umbral = (z < -umbral_z) & ~(z_prev < -umbral_z)
    cruce_sobre_umbral = (z > umbral_z) & ~(z_prev > umbral_z)

    # Cruce de cero (para salida por reversión)
    cruce_cero_desde_abajo = (z >= 0) & (z_prev < 0)
    cruce_cero_desde_arriba = (z <= 0) & (z_prev > 0)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    z_prev_vals = z_prev.values
    valid = ~np.isnan(z_vals) & ~np.isnan(z_prev_vals)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        zpi = z_prev_vals[i]

        if posicion == 0:
            if zi < -umbral_z and not (zpi < -umbral_z):
                posicion = 1
                barras_en_posicion = 0
                entradas_largo_arr[i] = True
            elif zi > umbral_z and not (zpi > umbral_z):
                posicion = -1
                barras_en_posicion = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_posicion += 1
            reversion = (zi >= 0) and (zpi < 0)
            por_tiempo = barras_en_posicion >= barras_max
            if reversion or por_tiempo:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            reversion = (zi <= 0) and (zpi > 0)
            por_tiempo = barras_en_posicion >= barras_max
            if reversion or por_tiempo:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto