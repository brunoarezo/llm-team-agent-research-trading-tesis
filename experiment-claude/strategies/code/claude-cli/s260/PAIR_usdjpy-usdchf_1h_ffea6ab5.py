import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_med": (60, 400, "int"),
    "n_rango": (10, 40, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.2, 1.2, "float"),
    "hold_max": (12, 120, "int"),
}


def _ratio_stats(df_a, df_b, n_med):
    ratio = df_a["close"] / df_b["close"]
    mediana = ratio.rolling(n_med, min_periods=n_med).median()
    sigma = ratio.rolling(n_med, min_periods=n_med).std()
    z = (ratio - mediana) / sigma
    return ratio, mediana, sigma, z


def indicators(df_a, df_b, n_med, n_rango, z_in, z_out, hold_max):
    ratio, mediana, sigma, z = _ratio_stats(df_a, df_b, n_med)

    rango_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    rango_b = (df_b["high"] - df_b["low"]) / df_b["close"]
    mediana_rango_a = rango_a.rolling(n_rango, min_periods=n_rango).median()
    mediana_rango_b = rango_b.rolling(n_rango, min_periods=n_rango).median()

    rango_a_prev = rango_a.shift(1)
    rango_b_prev = rango_b.shift(1)
    mediana_rango_a_prev = mediana_rango_a.shift(1)
    mediana_rango_b_prev = mediana_rango_b.shift(1)

    dislocacion = (rango_a_prev > mediana_rango_a_prev) | (rango_b_prev > mediana_rango_b_prev)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["mediana_ratio"] = mediana
    out["sigma_ratio"] = sigma
    out["z"] = z
    out["rango_a_prev"] = rango_a_prev
    out["rango_b_prev"] = rango_b_prev
    out["mediana_rango_a_prev"] = mediana_rango_a_prev
    out["mediana_rango_b_prev"] = mediana_rango_b_prev
    out["dislocacion"] = dislocacion
    return out


def generate_signals(df_a, df_b, n_med, n_rango, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_med, n_rango, z_in, z_out, hold_max)
    z = ind["z"]
    dislocacion = ind["dislocacion"]

    valido = z.notna() & dislocacion

    entradas_largo = valido & (z < -z_in)
    entradas_corto = valido & (z > z_in)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    entradas_largo_arr = entradas_largo.to_numpy().copy()
    entradas_corto_arr = entradas_corto.to_numpy().copy()
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    z_stop = z_in + 1.5

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valida = not np.isnan(zi)

        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if zi_valida and zi > -z_out:
                salir = True
            elif zi_valida and zi < -z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if zi_valida and zi < z_out:
                salir = True
            elif zi_valida and zi > z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False

        if posicion == 0:
            if entradas_largo_arr[i] and entradas_corto_arr[i]:
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
            elif entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0
        else:
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto