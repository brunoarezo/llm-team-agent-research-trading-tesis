import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.5, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 plano, 1 largo del spread, -1 corto del spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        zp = z_prev_vals[i]

        if np.isnan(zi) or np.isnan(zp):
            continue

        if posicion == 0:
            cruce_bajo = (zi < -umbral_entrada) and (zp >= -umbral_entrada)
            cruce_alto = (zi > umbral_entrada) and (zp <= umbral_entrada)

            if cruce_bajo:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruce_alto:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            reversion = abs(zi) <= umbral_salida
            tiempo_agotado = barras_en_posicion >= hold_max

            if reversion or tiempo_agotado:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            reversion = abs(zi) <= umbral_salida
            tiempo_agotado = barras_en_posicion >= hold_max

            if reversion or tiempo_agotado:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto