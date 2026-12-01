import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (5, 40, "int"),
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, n_ret, lookback, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(n_ret))
    r_b = np.log(close_b / close_b.shift(n_ret))

    d = r_a - r_b
    media = d.rolling(lookback).mean()
    desv = d.rolling(lookback).std()

    z = (d - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ret, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n_ret, lookback, z_entry, z_exit, hold_max)
    z = ind["z"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion == 1:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if posicion == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto