import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "max_hold": (5, 60, "int"),
    "vol_lookback": (100, 400, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, max_hold, vol_lookback):
    # df_a = usdcad, df_b = audusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    # S = log(CAD/USD) - log(AUD/USD) = -log(usdcad) - log(audusd)
    spread = -np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    desv = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - media) / desv

    # filtro de volatilidad: desv actual por encima de su mediana de 250 barras
    desv_mediana = desv.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    desv_suficiente = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["desv_suficiente"] = desv_suficiente

    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, max_hold, vol_lookback):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, max_hold, vol_lookback)
    z = ind["z"]
    filtro_vol = ind["desv_suficiente"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    # condiciones crudas de entrada (spread barato -> largo spread; spread caro -> corto spread)
    cond_entry_long_raw = (z < -z_entry) & filtro_vol & z_valid
    cond_entry_short_raw = (z > z_entry) & filtro_vol & z_valid
    cond_exit_z = (z.abs() < z_exit) & z_valid

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            # solo se puede entrar si no hay ya señal contraria simultánea (mutuamente excluyentes por construcción if/elif)
            if cond_entry_long_raw.iloc[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif cond_entry_short_raw.iloc[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if cond_exit_z.iloc[i] or bars_in_pos >= max_hold:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if cond_exit_z.iloc[i] or bars_in_pos >= max_hold:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto