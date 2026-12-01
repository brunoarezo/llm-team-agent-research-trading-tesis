import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_lookback": (20, 200, "int"),
}


def _spread_stats(df_a, df_b, ventana, vol_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    vol_mediana = desv.rolling(vol_lookback, min_periods=vol_lookback).median()
    filtro_vol = desv > vol_mediana

    return spread, media, desv, z, vol_mediana, filtro_vol


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_lookback):
    spread, media, desv, z, vol_mediana, filtro_vol = _spread_stats(
        df_a, df_b, ventana, vol_lookback
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["filtro_vol"] = filtro_vol
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max, vol_lookback):
    spread, media, desv, z, vol_mediana, filtro_vol = _spread_stats(
        df_a, df_b, ventana, vol_lookback
    )

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    filtro_vals = filtro_vol.fillna(False).to_numpy()

    posicion = 0  # 0 flat, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        filtro_ok = filtro_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if filtro_ok and zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif filtro_ok and zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto