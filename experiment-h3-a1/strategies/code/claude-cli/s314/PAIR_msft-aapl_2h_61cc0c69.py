import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(ventana, min_periods=ventana).mean()
    desv = ratio.rolling(ventana, min_periods=ventana).std()
    z = (ratio - media) / desv

    ratio_prev = ratio.shift(1)
    min_prev = ratio.shift(1).rolling(ventana, min_periods=ventana).min()
    max_prev = ratio.shift(1).rolling(ventana, min_periods=ventana).max()

    z_prev = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    out["ratio_prev"] = ratio_prev
    out["min_prev"] = min_prev
    out["max_prev"] = max_prev

    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max)

    z_prev = ind["z_prev"]
    ratio_prev = ind["ratio_prev"]
    min_prev = ind["min_prev"]
    max_prev = ind["max_prev"]

    valid = z_prev.notna() & ratio_prev.notna() & min_prev.notna() & max_prev.notna()

    entradas_largo = valid & (z_prev <= -z_entry) & (ratio_prev > min_prev)
    entradas_corto = valid & (z_prev >= z_entry) & (ratio_prev < max_prev)

    # Exclusividad estricta (no deberían solaparse, pero se fuerza por seguridad)
    ambos = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~ambos
    entradas_corto = entradas_corto & ~ambos

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_arr = ind["z"].to_numpy()
    z_prev_arr = z_prev.to_numpy()
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    valid_arr = valid.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if not valid_arr[i]:
                salir = False
            else:
                z_actual = z_prev_arr[i]
                salir = (z_actual >= -z_exit) or (z_actual <= -z_stop) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if not valid_arr[i]:
                salir = False
            else:
                z_actual = z_prev_arr[i]
                salir = (z_actual <= z_exit) or (z_actual >= z_stop) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto