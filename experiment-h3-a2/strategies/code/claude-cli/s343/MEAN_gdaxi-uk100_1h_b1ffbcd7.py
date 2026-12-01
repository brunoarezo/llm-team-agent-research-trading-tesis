import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "imp_sigma": (0.5, 2.5, "float"),
}

HOUR_INI = 14
HOUR_FIN = 17
HOLD_MAX = 8


def _common_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    r = np.log(close_a) - np.log(close_b)
    return idx, r


def indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, imp_sigma):
    idx, r = _common_spread(df_a, df_b)

    mean_r = r.rolling(lookback, min_periods=lookback).mean()
    std_r = r.rolling(lookback, min_periods=lookback).std()
    z = (r - mean_r) / std_r

    dr = r.diff()
    std_dr = dr.rolling(lookback, min_periods=lookback).std()

    hour = pd.Series(idx.hour, index=idx)
    en_ventana = (hour >= HOUR_INI) & (hour <= HOUR_FIN)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["z"] = z
    out["dr"] = dr
    out["std_dr"] = std_dr
    out["en_ventana"] = en_ventana

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, z_stop, imp_sigma):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, imp_sigma)
    idx = ind.index

    z = ind["z"]
    dr = ind["dr"]
    std_dr = ind["std_dr"]
    en_ventana = ind["en_ventana"]

    valid = z.notna() & std_dr.notna()

    impacto_abajo = (-dr) > (imp_sigma * std_dr)
    impacto_arriba = dr > (imp_sigma * std_dr)

    cond_barata = (z < -z_entry) & impacto_abajo & en_ventana & valid
    cond_cara = (z > z_entry) & impacto_arriba & en_ventana & valid

    entradas_largo = cond_barata & (~cond_cara)
    entradas_corto = cond_cara & (~cond_barata)

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    valid_vals = valid.to_numpy()
    entradas_largo_arr = entradas_largo.to_numpy().copy()
    entradas_corto_arr = entradas_corto.to_numpy().copy()
    salidas_largo_arr = np.zeros(len(idx), dtype=bool)
    salidas_corto_arr = np.zeros(len(idx), dtype=bool)

    n = len(idx)
    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            zi = z_vals[i]
            vi = valid_vals[i]
            salir = False
            if vi and not math.isnan(zi):
                if abs(zi) < z_exit:
                    salir = True
                elif abs(zi) > z_stop:
                    salir = True
            if barras_en_pos >= HOLD_MAX:
                salir = True
            if salir:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False
        elif en_corto:
            barras_en_pos += 1
            zi = z_vals[i]
            vi = valid_vals[i]
            salir = False
            if vi and not math.isnan(zi):
                if abs(zi) < z_exit:
                    salir = True
                elif abs(zi) > z_stop:
                    salir = True
            if barras_en_pos >= HOLD_MAX:
                salir = True
            if salir:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False
        else:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
                entradas_corto_arr[i] = False
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0
                entradas_largo_arr[i] = False

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto