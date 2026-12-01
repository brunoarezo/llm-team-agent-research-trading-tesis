import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _zscore_normalizado(df, ventana):
    log_p = np.log(df["close"])
    media = log_p.rolling(window=ventana, min_periods=ventana).mean()
    std = log_p.rolling(window=ventana, min_periods=ventana).std()
    z = (log_p - media) / std
    return z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    z_a = _zscore_normalizado(df_a, ventana)
    z_b = _zscore_normalizado(df_b, ventana)

    z_a, z_b = z_a.align(z_b, join="inner")

    spread_z = z_a - z_b

    out = pd.DataFrame(index=spread_z.index)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread_z"] = spread_z
    out["spread_z_prev"] = spread_z.shift(1)
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_stop"] = umbral_stop
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)

    spread_z = ind["spread_z"]
    spread_z_prev = ind["spread_z_prev"]

    idx = spread_z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = spread_z.notna() & spread_z_prev.notna()

    # Cruce hacia abajo por debajo de -umbral_entrada (spread barato -> largo del spread)
    cruce_abajo_entrada = valid & (spread_z_prev >= -umbral_entrada) & (spread_z < -umbral_entrada)
    # Cruce hacia arriba por encima de +umbral_entrada (spread caro -> corto del spread)
    cruce_arriba_entrada = valid & (spread_z_prev <= umbral_entrada) & (spread_z > umbral_entrada)

    # Simulación de estado secuencial: se necesita rastrear posición abierta,
    # barras en posición, y condiciones de salida por reversión/stop/tiempo.
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = spread_z.values
    z_valid = valid.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    cruce_abajo_arr = cruce_abajo_entrada.values
    cruce_arriba_arr = cruce_arriba_entrada.values

    for i in range(n):
        if not z_valid[i]:
            continue

        z = z_vals[i]

        if posicion == 0:
            if cruce_abajo_arr[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_arriba_arr[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if z >= -umbral_salida:
                salir = True
            elif z <= -umbral_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if z <= umbral_salida:
                salir = True
            elif z >= umbral_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto