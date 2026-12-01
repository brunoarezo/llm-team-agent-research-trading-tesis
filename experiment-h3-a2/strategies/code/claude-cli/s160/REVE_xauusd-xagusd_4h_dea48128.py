import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "asim": (1.0, 2.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, asim, z_exit, hold_max):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])

    media = log_ratio.rolling(lookback).mean()
    desv = log_ratio.rolling(lookback).std()

    z = (log_ratio - media) / desv

    vol_ref = lookback * 5
    vol_mediana = desv.rolling(vol_ref, min_periods=lookback).median()
    filtro_vol = desv > vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["filtro_vol"] = filtro_vol

    return out


def generate_signals(df_a, df_b, lookback, z_entry, asim, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, asim, z_exit, hold_max)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    umbral_corto = z_entry * asim

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    filtro_vals = filtro_vol.values

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if fi and zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif fi and zi > umbral_corto:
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