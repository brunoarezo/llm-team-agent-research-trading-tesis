import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (2, 12, "int"),
    "lookback": (20, 150, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (-1.0, 1.0, "float"),
    "hold_max": (4, 60, "int"),
}

BETA = 1.6


def indicators(df_a, df_b, ret_n, lookback, entry_z, exit_z, hold_max):
    close_ag = df_a["close"]
    close_au = df_b["close"]

    log_ag = np.log(close_ag)
    log_au = np.log(close_au)

    r_ag = log_ag - log_ag.shift(ret_n)
    r_au = log_au - log_au.shift(ret_n)

    e = r_ag - BETA * r_au
    sigma = e.rolling(lookback).std()
    ze = e / sigma

    out = pd.DataFrame(index=df_a.index)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["exceso"] = e
    out["sigma_exceso"] = sigma
    out["ze"] = ze
    return out


def generate_signals(df_a, df_b, ret_n, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ret_n, lookback, entry_z, exit_z, hold_max)
    ze = ind["ze"]
    r_au = ind["r_au"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = ze.notna() & r_au.notna()

    en_posicion = False
    barras_en_pos = 0

    ze_vals = ze.values
    rau_vals = r_au.values
    valid_vals = valid.values

    for i in range(n):
        if not en_posicion:
            if valid_vals[i] and ze_vals[i] < -entry_z and rau_vals[i] >= 0:
                entradas_largo.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if valid_vals[i] and ze_vals[i] >= exit_z:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0

    # No hay operativa en corto: la idea solo opera sobreventa idiosincrásica de la plata.
    return entradas_largo, salidas_largo, entradas_corto, salidas_corto