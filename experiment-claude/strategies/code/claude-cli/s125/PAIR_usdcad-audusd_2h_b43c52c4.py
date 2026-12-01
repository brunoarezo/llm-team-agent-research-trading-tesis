import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _preparar(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    return a, b, idx


def indicators(df_a, df_b, ventana, z_entrada, hold_max):
    a, b, idx = _preparar(df_a, df_b)

    close_a = a["close"]
    close_b = b["close"]

    # Retornos logarítmicos barra a barra (solo barras cerradas, sin look-ahead)
    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    # Retorno acumulado sobre la ventana
    cumret_a = ret_a.rolling(ventana).sum()
    cumret_b = ret_b.rolling(ventana).sum()

    # Normalización por la volatilidad realizada de cada pata en la misma ventana,
    # para que ambos retornos acumulados sean comparables en escala
    vol_a = ret_a.rolling(ventana).std() * math.sqrt(ventana)
    vol_b = ret_b.rolling(ventana).std() * math.sqrt(ventana)
    vol_a = vol_a.replace(0.0, np.nan)
    vol_b = vol_b.replace(0.0, np.nan)

    norm_a = cumret_a / vol_a
    norm_b = cumret_b / vol_b

    # Residuo: usdcad normalizado menos audusd normalizado
    residual = norm_a - norm_b

    resid_mean = residual.rolling(ventana).mean()
    resid_std = residual.rolling(ventana).std().replace(0.0, np.nan)

    zscore = (residual - resid_mean) / resid_std

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "cumret_a": cumret_a,
            "cumret_b": cumret_b,
            "norm_a": norm_a,
            "norm_b": norm_b,
            "residual": residual,
            "resid_mean": resid_mean,
            "resid_std": resid_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(z)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    position = 0  # 0: plano, 1: largo el spread, -1: corto el spread
    bars_in_pos = 0

    for i in range(1, n):
        cur_z = z_vals[i]
        prev_z = z_vals[i - 1]

        if np.isnan(cur_z) or np.isnan(prev_z):
            continue

        if position == 0:
            if cur_z <= -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif cur_z >= z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            cruce_cero = (prev_z < 0.0) and (cur_z >= 0.0)
            if cruce_cero or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            cruce_cero = (prev_z > 0.0) and (cur_z <= 0.0)
            if cruce_cero or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto