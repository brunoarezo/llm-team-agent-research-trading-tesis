import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_barras": (2, 8, "int"),
    "div_umbral": (0.5, 3.0, "float"),
    "vol_n": (20, 200, "int"),
    "hold_max": (4, 60, "int"),
}


def _ret_diff_stats(df_a, df_b, vol_n):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()
    diff = ret_a - ret_b
    std_diff = diff.rolling(vol_n, min_periods=vol_n).std()
    return ret_a, ret_b, diff, std_diff


def indicators(df_a, df_b, k_barras, div_umbral, vol_n, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    ret_a, ret_b, diff, std_diff = _ret_diff_stats(df_a, df_b, vol_n)

    # Acumulado del diferencial de retornos en las ultimas k_barras (rolling, sin futuro)
    diff_acum_k = diff.rolling(k_barras, min_periods=k_barras).sum()

    # Umbral en unidades de desviacion tipica del diferencial (escalado por sqrt(k) para nivel acumulado)
    umbral_nivel = div_umbral * std_diff * math.sqrt(k_barras)

    # Signos opuestos en al menos una barra de la ventana de k: contamos barras
    # donde signo(ret_a) != signo(ret_b) y ambos no nulos
    signo_opuesto = (
        (np.sign(ret_a) != np.sign(ret_b))
        & (ret_a != 0)
        & (ret_b != 0)
    )
    n_opuestos_k = signo_opuesto.rolling(k_barras, min_periods=k_barras).sum()

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["std_diff"] = std_diff
    out["diff_acum_k"] = diff_acum_k
    out["umbral_nivel"] = umbral_nivel
    out["n_opuestos_k"] = n_opuestos_k

    return out


def generate_signals(df_a, df_b, k_barras, div_umbral, vol_n, hold_max):
    ind = indicators(df_a, df_b, k_barras, div_umbral, vol_n, hold_max)

    diff_acum_k = ind["diff_acum_k"]
    umbral_nivel = ind["umbral_nivel"]
    n_opuestos_k = ind["n_opuestos_k"]
    diff = ind["diff"]

    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = diff_acum_k.notna() & umbral_nivel.notna() & n_opuestos_k.notna()

    hay_opuesto = n_opuestos_k >= 1

    # Spread barato: xbrusd (A) se retrasa frente a xtiusd (B) => diff_acum_k muy negativo
    cond_barato = valido & hay_opuesto & (diff_acum_k < -umbral_nivel)
    # Spread caro: A se adelanta a B => diff_acum_k muy positivo
    cond_caro = valido & hay_opuesto & (diff_acum_k > umbral_nivel)

    diff_arr = diff.to_numpy()
    barato_arr = cond_barato.to_numpy()
    caro_arr = cond_caro.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0
    diff_acum_desde_entrada = 0.0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        d = diff_arr[i]
        d_valid = not np.isnan(d)

        if en_largo:
            barras_en_pos += 1
            if d_valid:
                diff_acum_desde_entrada += d
            salir = (diff_acum_desde_entrada >= 0) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
                diff_acum_desde_entrada = 0.0
        elif en_corto:
            barras_en_pos += 1
            if d_valid:
                diff_acum_desde_entrada += d
            salir = (diff_acum_desde_entrada <= 0) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
                diff_acum_desde_entrada = 0.0

        if not en_largo and not en_corto:
            if barato_arr[i]:
                entradas_largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
                diff_acum_desde_entrada = 0.0
            elif caro_arr[i]:
                entradas_corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0
                diff_acum_desde_entrada = 0.0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto