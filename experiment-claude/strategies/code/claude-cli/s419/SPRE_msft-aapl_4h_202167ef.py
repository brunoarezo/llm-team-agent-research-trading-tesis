import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (40, 260, "int"),
    "vol_lookback": (10, 60, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 35, "int"),
}


def _spread_zscore(df_a, df_b, ventana_z, vol_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana_z, min_periods=ventana_z).mean()
    std_spread = spread.rolling(ventana_z, min_periods=ventana_z).std(ddof=0)

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_a = ret_a.rolling(vol_lookback, min_periods=vol_lookback).std(ddof=0)
    vol_b = ret_b.rolling(vol_lookback, min_periods=vol_lookback).std(ddof=0)
    vol_conjunta = np.sqrt(vol_a ** 2 + vol_b ** 2)

    denom = std_spread.replace(0, np.nan)
    z_bruto = (spread - media) / denom

    vol_denom = vol_conjunta.replace(0, np.nan)
    z_norm = z_bruto / vol_denom

    return spread, media, std_spread, vol_conjunta, z_norm


def indicators(df_a, df_b, ventana_z, vol_lookback, umbral_z, hold_max):
    spread, media, std_spread, vol_conjunta, z_norm = _spread_zscore(
        df_a, df_b, ventana_z, vol_lookback
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["std_spread"] = std_spread
    out["vol_conjunta"] = vol_conjunta
    out["z_norm"] = z_norm
    out["umbral_z"] = umbral_z
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana_z, vol_lookback, umbral_z, hold_max):
    _, _, _, _, z_norm = _spread_zscore(df_a, df_b, ventana_z, vol_lookback)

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
            if posicion != 0:
                barras_en_posicion += 1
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
            if z >= 0 or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if z <= 0 or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto