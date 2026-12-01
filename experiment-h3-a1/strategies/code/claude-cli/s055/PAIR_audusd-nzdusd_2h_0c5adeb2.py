import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (2, 12, "int"),
    "vol_n": (20, 100, "int"),
    "div_umbral": (1.0, 3.5, "float"),
    "vol_ratio_min": (0.8, 1.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df_a, df_b, k, vol_n, div_umbral, vol_ratio_min, hold_max):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    ret_a_k = ret_a.rolling(k).sum()
    ret_b_k = ret_b.rolling(k).sum()

    diff_k = ret_a_k - ret_b_k

    diff_1 = ret_a - ret_b
    vol_diff = diff_1.rolling(vol_n).std()
    vol_diff_mediana = vol_diff.rolling(vol_n).median()

    div_score = diff_k / vol_diff.replace(0.0, np.nan)
    vol_ratio = vol_diff / vol_diff_mediana.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ret_a_k"] = ret_a_k
    out["ret_b_k"] = ret_b_k
    out["diff_k"] = diff_k
    out["diff_1"] = diff_1
    out["vol_diff"] = vol_diff
    out["vol_diff_mediana"] = vol_diff_mediana
    out["div_score"] = div_score
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, k, vol_n, div_umbral, vol_ratio_min, hold_max):
    ind = indicators(df_a, df_b, k, vol_n, div_umbral, vol_ratio_min, hold_max)

    n = len(df_a)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    div_score = ind["div_score"].to_numpy()
    vol_ratio = ind["vol_ratio"].to_numpy()
    diff_1 = ind["diff_1"].to_numpy()

    valid = ~(np.isnan(div_score) | np.isnan(vol_ratio) | np.isnan(diff_1))

    barato = valid & (div_score <= -div_umbral) & (vol_ratio >= vol_ratio_min)
    caro = valid & (div_score >= div_umbral) & (vol_ratio >= vol_ratio_min)

    en_largo = False
    en_corto = False
    barras_en_pos = 0
    acumulado_desde_entrada = 0.0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        d1 = diff_1[i]
        d1_valido = not np.isnan(d1)

        if en_largo:
            barras_en_pos += 1
            if d1_valido:
                acumulado_desde_entrada += d1
            salir = (acumulado_desde_entrada >= 0.0) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
                acumulado_desde_entrada = 0.0

        elif en_corto:
            barras_en_pos += 1
            if d1_valido:
                acumulado_desde_entrada += d1
            salir = (acumulado_desde_entrada <= 0.0) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
                acumulado_desde_entrada = 0.0

        else:
            if barato[i]:
                entradas_largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
                acumulado_desde_entrada = 0.0
            elif caro[i]:
                entradas_corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0
                acumulado_desde_entrada = 0.0

    entradas_largo = pd.Series(entradas_largo_arr, index=index)
    salidas_largo = pd.Series(salidas_largo_arr, index=index)
    entradas_corto = pd.Series(entradas_corto_arr, index=index)
    salidas_corto = pd.Series(salidas_corto_arr, index=index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto