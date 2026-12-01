import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "hold_max": (10, 250, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Cruce de entrada: barato -> largo spread; caro -> corto spread
    cruce_bajista = (z_prev >= -entry_z) & (z < -entry_z)
    cruce_alcista = (z_prev <= entry_z) & (z > entry_z)

    valid = z.notna() & z_prev.notna()
    cruce_bajista = cruce_bajista & valid
    cruce_alcista = cruce_alcista & valid

    # Estado de posición simulado barra a barra para gestionar salidas
    # por reversión, stop estructural y tiempo máximo en la posición.
    position = 0  # 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    cruce_bajista_arr = cruce_bajista.values
    cruce_alcista_arr = cruce_alcista.values

    for i in range(n):
        zi = z_vals[i]

        if position == 1:
            bars_in_pos += 1
            zi_valid = not math.isnan(zi)
            salir = False
            if zi_valid and abs(zi) < exit_z:
                salir = True
            elif zi_valid and zi < -stop_z:
                salir = True
            elif bars_in_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo_arr[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            zi_valid = not math.isnan(zi)
            salir = False
            if zi_valid and abs(zi) < exit_z:
                salir = True
            elif zi_valid and zi > stop_z:
                salir = True
            elif bars_in_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto_arr[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if cruce_bajista_arr[i]:
                entradas_largo_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif cruce_alcista_arr[i]:
                entradas_corto_arr[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto