import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vent": (5, 60, "int"),
    "n_norm": (30, 300, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _zscore(df_a, df_b, n_vent, n_norm):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    s = ret_a.rolling(n_vent).sum() - ret_b.rolling(n_vent).sum()

    media = s.rolling(n_norm).mean().shift(1)
    sigma = s.rolling(n_norm).std().shift(1)

    z = (s - media) / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    return s, media, sigma, z


def indicators(df_a, df_b, n_vent, n_norm, umbral_z, umbral_salida, hold_max):
    s, media, sigma, z = _zscore(df_a, df_b, n_vent, n_norm)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = s
    df["media"] = media
    df["sigma"] = sigma
    df["z"] = z
    return df


def generate_signals(df_a, df_b, n_vent, n_norm, umbral_z, umbral_salida, hold_max):
    _, _, _, z = _zscore(df_a, df_b, n_vent, n_norm)

    z_valida = z.fillna(0.0)

    barato = z_valida < -umbral_z
    caro = z_valida > umbral_z
    cerca_media = z_valida.abs() < umbral_salida

    n = len(z_valida)
    entradas_largo = pd.Series(False, index=z_valida.index)
    salidas_largo = pd.Series(False, index=z_valida.index)
    entradas_corto = pd.Series(False, index=z_valida.index)
    salidas_corto = pd.Series(False, index=z_valida.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    idx = z_valida.index
    for i in range(n):
        if pd.isna(z.iloc[i]):
            continue

        if posicion == 0:
            if barato.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if cerca_media.iloc[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cerca_media.iloc[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto