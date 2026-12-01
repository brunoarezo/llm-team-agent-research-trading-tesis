import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 80, "int"),
    "lookback": (30, 300, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, lookback, entry_z, exit_z, hold_max):
    # df_a = ndx, df_b = sp500
    r_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    r_b = (df_b["high"] - df_b["low"]) / df_b["close"]

    media_r_a = r_a.rolling(ventana).mean()
    media_r_b = r_b.rolling(ventana).mean()

    d = media_r_a / media_r_b

    media_d = d.rolling(lookback).mean()
    desv_d = d.rolling(lookback).std()

    z_d = (d - media_d) / desv_d

    ret_ndx_w = df_a["close"] / df_a["close"].shift(ventana) - 1.0

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["media_r_a"] = media_r_a
    out["media_r_b"] = media_r_b
    out["d"] = d
    out["media_d"] = media_d
    out["desv_d"] = desv_d
    out["z_d"] = z_d
    out["ret_ndx_w"] = ret_ndx_w

    return out


def generate_signals(df_a, df_b, ventana, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, lookback, entry_z, exit_z, hold_max)

    z_d = ind["z_d"].shift(1)
    ret_ndx_w = ind["ret_ndx_w"].shift(1)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    dispersion_alta = z_d > entry_z
    dispersion_normal = z_d < exit_z

    # Dispersión alta por empuje al alza de ndx -> spread caro -> corto spread
    señal_corto_bruta = dispersion_alta & (ret_ndx_w > 0)
    # Dispersión alta por caída de ndx -> spread barato -> largo spread
    señal_largo_bruta = dispersion_alta & (ret_ndx_w < 0)

    valid = z_d.notna() & ret_ndx_w.notna()
    señal_corto_bruta = señal_corto_bruta & valid
    señal_largo_bruta = señal_largo_bruta & valid
    dispersion_normal = dispersion_normal & valid

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if position == 0:
            if señal_largo_bruta.iloc[i]:
                entradas_largo.iloc[i] = True
                position = 1
                barras_en_pos = 0
            elif señal_corto_bruta.iloc[i]:
                entradas_corto.iloc[i] = True
                position = -1
                barras_en_pos = 0
        elif position == 1:
            barras_en_pos += 1
            if dispersion_normal.iloc[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                barras_en_pos = 0
        elif position == -1:
            barras_en_pos += 1
            if dispersion_normal.iloc[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto