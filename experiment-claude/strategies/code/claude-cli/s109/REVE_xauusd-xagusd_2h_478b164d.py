import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(lookback, min_periods=lookback).mean()
    desviacion = s.rolling(lookback, min_periods=lookback).std()
    z = (s - media) / desviacion

    # Volatilidad realizada de la plata (retornos log de cierre) sobre vol_n barras,
    # reutilizando lookback como ventana de referencia para su mediana (sin parámetro extra).
    ret_b = np.log(close_b) - np.log(close_b.shift(1))
    vol_n = max(5, lookback // 4)
    vol_b = ret_b.rolling(vol_n, min_periods=vol_n).std()
    vol_b_mediana = vol_b.rolling(lookback, min_periods=lookback).median()
    vol_activa = vol_b > vol_b_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_b"] = vol_b
    out["vol_b_mediana"] = vol_b_mediana
    out["vol_activa"] = vol_activa
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]
    vol_activa = ind["vol_activa"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_activa.to_numpy()
    valid = ~np.isnan(z_vals)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < exit_z or abs(zi) > stop_z or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < exit_z or abs(zi) > stop_z or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if vol_vals[i] and zi > entry_z:
                entradas_largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
            elif vol_vals[i] and zi < -entry_z:
                entradas_corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto