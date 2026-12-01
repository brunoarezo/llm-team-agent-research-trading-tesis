import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (5, 40, "int"),
    "lookback": (30, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, n_ret, lookback, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retorno logaritmico acumulado de N barras cerradas (sin usar la barra futura)
    ret_a = log_a - log_a.shift(n_ret)
    ret_b = log_b - log_b.shift(n_ret)

    # usdcad entra con signo invertido: spread = ret_audusd - ret_usdcad
    spread = ret_a - ret_b

    media = spread.rolling(lookback).mean()
    desv = spread.rolling(lookback).std()

    # mediana movil de la propia desviacion para filtrar compresion de volatilidad
    desv_mediana = desv.rolling(200).median()

    z = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["desv_mediana"] = desv_mediana
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ret, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n_ret, lookback, z_entry, z_exit, hold_max)
    z = ind["z"]
    desv = ind["desv"]
    desv_mediana = ind["desv_mediana"]

    valid = z.notna() & desv.notna() & desv_mediana.notna()
    desv_ok = desv > desv_mediana

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    valid_vals = valid.values
    desv_ok_vals = desv_ok.values

    for i in range(len(idx)):
        if not valid_vals[i]:
            # sin datos suficientes: no se puede evaluar, se mantiene estado sin operar
            if en_largo or en_corto:
                barras_en_pos += 1
            continue

        zi = z_vals[i]

        if en_largo:
            barras_en_pos += 1
            if zi > -z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if zi < z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        # sin posicion abierta: evaluar entradas (mutuamente excluyentes)
        if desv_ok_vals[i]:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto