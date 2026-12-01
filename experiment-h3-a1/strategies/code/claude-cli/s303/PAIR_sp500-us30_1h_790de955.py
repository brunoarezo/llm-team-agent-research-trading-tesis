import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def _spread_zscore(df_a, df_b, z_win):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=z_win, min_periods=z_win).mean()
    desv = spread.rolling(window=z_win, min_periods=z_win).std()

    zscore = (spread - media) / desv.replace(0, np.nan)

    return spread, media, desv, zscore


def indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max):
    spread, media, desv, zscore = _spread_zscore(df_a, df_b, z_win)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = np.log(df_a["close"])
    out["log_b"] = np.log(df_b["close"])
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, hold_max):
    spread, media, desv, zscore = _spread_zscore(df_a, df_b, z_win)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    e_largo = np.zeros(n, dtype=bool)
    s_largo = np.zeros(n, dtype=bool)
    e_corto = np.zeros(n, dtype=bool)
    s_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if zi <= -z_entrada:
                posicion = 1
                barras_en_posicion = 0
                e_largo[i] = True
            elif zi >= z_entrada:
                posicion = -1
                barras_en_posicion = 0
                e_corto[i] = True
        else:
            barras_en_posicion += 1

            if posicion == 1:
                if zi >= -z_salida or barras_en_posicion >= hold_max:
                    s_largo[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if zi <= z_salida or barras_en_posicion >= hold_max:
                    s_corto[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    entradas_largo = pd.Series(e_largo, index=idx)
    salidas_largo = pd.Series(s_largo, index=idx)
    entradas_corto = pd.Series(e_corto, index=idx)
    salidas_corto = pd.Series(s_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto