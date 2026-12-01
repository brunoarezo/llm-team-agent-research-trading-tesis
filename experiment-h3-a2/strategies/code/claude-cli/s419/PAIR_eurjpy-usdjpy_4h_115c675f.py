import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (15, 200, "int"),
    "vol_lookback": (10, 80, "int"),
    "umbral_z": (0.5, 3.5, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (3, 40, "int"),
}


def _zscore_normalizado(df_a, df_b, ventana_z, vol_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    sigma_spread = spread.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_a = ret_a.rolling(window=vol_lookback, min_periods=vol_lookback).std(ddof=0)
    vol_b = ret_b.rolling(window=vol_lookback, min_periods=vol_lookback).std(ddof=0)
    vol_conjunta = np.sqrt(vol_a**2 + vol_b**2)

    z_bruto = (spread - media) / sigma_spread.replace(0.0, np.nan)
    z_norm = z_bruto / vol_conjunta.replace(0.0, np.nan)

    return spread, media, sigma_spread, vol_conjunta, z_norm


def indicators(df_a, df_b, ventana_z, vol_lookback, umbral_z, umbral_salida, hold_max):
    spread, media, sigma_spread, vol_conjunta, z_norm = _zscore_normalizado(
        df_a, df_b, ventana_z, vol_lookback
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["sigma_spread"] = sigma_spread
    out["vol_conjunta"] = vol_conjunta
    out["z_norm"] = z_norm
    return out


def generate_signals(df_a, df_b, ventana_z, vol_lookback, umbral_z, umbral_salida, hold_max):
    _, _, _, _, z_norm = _zscore_normalizado(df_a, df_b, ventana_z, vol_lookback)

    n = len(z_norm)
    idx = z_norm.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z_norm.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]
        if np.isnan(z):
            continue

        if posicion == 0:
            if z < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if z > -umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if z < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto