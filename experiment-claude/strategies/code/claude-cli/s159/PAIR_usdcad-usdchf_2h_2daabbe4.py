import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "hold_max": (20, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = log_spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (log_spread - media) / desvio.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cruce_abajo = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_arriba = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    valido = z.notna() & z_prev.notna()
    cruce_abajo = cruce_abajo & valido
    cruce_arriba = cruce_arriba & valido

    z_vals = z.to_numpy()
    n = len(idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    cruce_abajo_arr = cruce_abajo.to_numpy()
    cruce_arriba_arr = cruce_arriba.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        z_es_nan = math.isnan(zi) if zi is not None else True

        if posicion == 1:
            barras_en_posicion += 1
            salir = False
            if not z_es_nan and abs(zi) < umbral_salida:
                salir = True
            elif not z_es_nan and zi < -umbral_stop:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            if salir:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            salir = False
            if not z_es_nan and abs(zi) < umbral_salida:
                salir = True
            elif not z_es_nan and zi > umbral_stop:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            if salir:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if cruce_abajo_arr[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruce_arriba_arr[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto