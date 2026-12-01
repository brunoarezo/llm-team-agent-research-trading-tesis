import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "disp_min": (0.8, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, disp_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media = r.rolling(window=lookback, min_periods=lookback).mean()
    desv = r.rolling(window=lookback, min_periods=lookback).std()

    lookback_largo = lookback * 4
    desv_largo = r.rolling(window=lookback_largo, min_periods=lookback_largo).std()

    z = (r - media) / desv

    dispersion_ok = desv > (desv_largo * disp_min)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["desv_largo"] = desv_largo
    out["z"] = z
    out["dispersion_ok"] = dispersion_ok
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, disp_min, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, disp_min, hold_max)
    z = ind["z"]
    dispersion_ok = ind["dispersion_ok"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    disp_vals = dispersion_ok.values
    valid = ~np.isnan(z_vals)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if disp_vals[i] and zi < -z_entry:
                position = 1
                barras_en_posicion = 0
                entradas_largo_arr[i] = True
            elif disp_vals[i] and zi > z_entry:
                position = -1
                barras_en_posicion = 0
                entradas_corto_arr[i] = True
        elif position == 1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                position = 0
                salidas_largo_arr[i] = True
        elif position == -1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                position = 0
                salidas_corto_arr[i] = True

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto