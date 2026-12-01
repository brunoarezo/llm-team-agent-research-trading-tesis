import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_disp": (0.0005, 0.01, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, min_disp, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desviacion = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["min_disp"] = min_disp
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, min_disp, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, min_disp, hold_max)
    z = ind["z"]
    desviacion = ind["desviacion"]

    valido = desviacion > min_disp

    barato = (z < -entry_z) & valido
    caro = (z > entry_z) & valido
    cerca_media = z.abs() < exit_z

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    barato_vals = barato.to_numpy()
    caro_vals = caro.to_numpy()
    cerca_vals = cerca_media.to_numpy()
    valido_vals = valido.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i] or np.isnan(z_vals[i]):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_vals[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if cerca_vals[i] or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if cerca_vals[i] or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto