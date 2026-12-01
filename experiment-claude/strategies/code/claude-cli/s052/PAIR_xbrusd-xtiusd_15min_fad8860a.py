import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "move_n": (2, 20, "int"),
    "hold_max": (4, 60, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, move_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean = spread.rolling(window=z_win, min_periods=z_win).mean()
    std = spread.rolling(window=z_win, min_periods=z_win).std()

    z = (spread - mean) / std

    ret_a = log_a - log_a.shift(move_n)
    ret_b = log_b - log_b.shift(move_n)

    dominancia_a = ret_a.abs() > ret_b.abs()
    dominancia_b = ret_b.abs() > ret_a.abs()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["dominancia_a"] = dominancia_a
    out["dominancia_b"] = dominancia_b

    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, move_n, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, move_n, hold_max)

    z = ind["z"]
    dominancia_a = ind["dominancia_a"]
    dominancia_b = ind["dominancia_b"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    dom_a_vals = dominancia_a.to_numpy()
    dom_b_vals = dominancia_b.to_numpy()

    valid = ~np.isnan(z_vals)

    cond_barato = valid & (z_vals < -z_in) & dom_a_vals
    cond_caro = valid & (z_vals > z_in) & dom_b_vals
    cond_reversion = valid & (np.abs(z_vals) < z_out)

    en_largo = pd.array([False] * n)
    en_corto = pd.array([False] * n)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if cond_barato[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif cond_caro[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        else:
            barras_en_pos += 1
            salir = cond_reversion[i] or (barras_en_pos >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto