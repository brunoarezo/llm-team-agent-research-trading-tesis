import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (60, 300, "int"),
    "n_vol": (20, 120, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (24, 240, "int"),
}


def _build_spread(df_a, df_b, n_media, n_vol):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=n_media, min_periods=n_media).mean()
    vol = spread.rolling(window=n_vol, min_periods=n_vol).std()

    z = (spread - media) / vol.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["vol"] = vol
    out["z"] = z
    return out


def indicators(df_a, df_b, n_media, n_vol, z_entrada, z_salida, hold_max):
    out = _build_spread(df_a, df_b, n_media, n_vol)
    return out


def generate_signals(df_a, df_b, n_media, n_vol, z_entrada, z_salida, hold_max):
    ind = _build_spread(df_a, df_b, n_media, n_vol)
    z = ind["z"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            reversion_completa = abs(zi) < z_salida
            tiempo_agotado = barras_en_posicion >= hold_max

            if posicion == 1 and (reversion_completa or tiempo_agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (reversion_completa or tiempo_agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto