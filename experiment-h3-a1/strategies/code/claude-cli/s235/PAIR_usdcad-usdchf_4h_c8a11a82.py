import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.1, 1.5, "float"),
    "max_edad": (3, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def _compute_z(df_a, df_b, lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    cum_ret_a = ret_a.rolling(window=lookback, min_periods=lookback).sum()
    cum_ret_b = ret_b.rolling(window=lookback, min_periods=lookback).sum()

    std_a = ret_a.rolling(window=lookback, min_periods=lookback).std()
    std_b = ret_b.rolling(window=lookback, min_periods=lookback).std()

    norm_a = cum_ret_a / std_a.replace(0, np.nan)
    norm_b = cum_ret_b / std_b.replace(0, np.nan)

    diff = norm_a - norm_b

    diff_mean = diff.rolling(window=lookback, min_periods=lookback).mean()
    diff_std = diff.rolling(window=lookback, min_periods=lookback).std()

    z = (diff - diff_mean) / diff_std.replace(0, np.nan)

    return diff, diff_mean, diff_std, z


def indicators(df_a, df_b, lookback, z_in, z_out, max_edad, hold_max):
    diff, diff_mean, diff_std, z = _compute_z(df_a, df_b, lookback)

    idx = z.index
    sign = np.sign(z.fillna(0.0))
    # barras desde el último cruce por cero del z-score
    cross = sign.ne(sign.shift(1)) & sign.ne(0)
    barras_desde_cruce = pd.Series(np.nan, index=idx)

    contador = np.inf
    valores = np.empty(len(idx))
    cross_arr = cross.to_numpy()
    z_arr = z.to_numpy()
    for i in range(len(idx)):
        if np.isnan(z_arr[i]):
            contador = np.inf
        elif cross_arr[i]:
            contador = 0
        else:
            if contador == np.inf:
                contador = np.inf
            else:
                contador += 1
        valores[i] = contador

    barras_desde_cruce = pd.Series(valores, index=idx)

    out = pd.DataFrame(index=idx)
    out["diff"] = diff
    out["diff_mean"] = diff_mean
    out["diff_std"] = diff_std
    out["zscore"] = z
    out["barras_desde_cruce"] = barras_desde_cruce
    return out


def generate_signals(df_a, df_b, lookback, z_in, z_out, max_edad, hold_max):
    ind = indicators(df_a, df_b, lookback, z_in, z_out, max_edad, hold_max)
    z = ind["zscore"]
    edad = ind["barras_desde_cruce"]
    idx = z.index
    n = len(idx)

    z_arr = z.to_numpy()
    edad_arr = edad.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_arr[i]
        edadi = edad_arr[i]

        if np.isnan(zi):
            # sin datos suficientes, no se opera; si hay posición abierta se mantiene
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            valid_edad = (not np.isnan(edadi)) and (edadi < max_edad)
            if zi < -z_in and valid_edad:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_in and valid_edad:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -z_out or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= z_out or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto