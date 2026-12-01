import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_cap):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ratio = (log_a - log_b).reindex(close_a.index)

    media = ratio.rolling(window=lookback, min_periods=lookback).mean()
    std = ratio.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (ratio - media) / std

    # media de largo plazo de la propia desviación típica, para el filtro
    # de ruptura estructural (expanding para no mirar al futuro)
    std_media_larga = std.expanding(min_periods=lookback).mean()
    vol_ratio = std / std_media_larga

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_media_larga"] = std_media_larga
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_cap):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_cap)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    vol_vals = vol_ratio.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]

        if np.isnan(zi) or np.isnan(voli):
            continue

        filtro_vol_ok = voli <= vol_cap

        if posicion == 0:
            if filtro_vol_ok and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif filtro_vol_ok and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto