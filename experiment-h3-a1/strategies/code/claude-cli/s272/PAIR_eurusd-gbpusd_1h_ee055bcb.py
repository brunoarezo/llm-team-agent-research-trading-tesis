import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, stop_z, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["z_prev"] = z.shift(1)
    return out


def generate_signals(df_a, df_b, ventana, entry_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, stop_z, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    valid = z.notna() & z_prev.notna()

    # Cruces de entrada: spread barato (cruza hacia abajo de -entry_z) -> largo spread
    cruce_abajo = valid & (z < -entry_z) & (z_prev >= -entry_z)
    # Spread caro (cruza hacia arriba de +entry_z) -> corto spread
    cruce_arriba = valid & (z > entry_z) & (z_prev <= entry_z)

    z_vals = z.values
    entrada_largo_vals = cruce_abajo.values
    entrada_corto_vals = cruce_arriba.values

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not np.isnan(zi) if zi is not None else False
        zi_valid = not pd.isna(zi)

        if pos == 1:
            barras_en_pos += 1
            salir = False
            if zi_valid and zi >= 0:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif zi_valid and zi < -stop_z:
                salir = True
            if salir:
                salidas_largo_arr[i] = True
                pos = 0
                barras_en_pos = 0

        elif pos == -1:
            barras_en_pos += 1
            salir = False
            if zi_valid and zi <= 0:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif zi_valid and zi > stop_z:
                salir = True
            if salir:
                salidas_corto_arr[i] = True
                pos = 0
                barras_en_pos = 0

        if pos == 0:
            if entrada_largo_vals[i]:
                entradas_largo_arr[i] = True
                pos = 1
                barras_en_pos = 0
            elif entrada_corto_vals[i]:
                entradas_corto_arr[i] = True
                pos = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto