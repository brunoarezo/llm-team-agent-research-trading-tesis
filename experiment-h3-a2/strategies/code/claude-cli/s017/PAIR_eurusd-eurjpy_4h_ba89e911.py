import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ancla": (100, 500, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_hold": (10, 150, "int"),
}


def _spread_z(df_a, df_b, n_ancla):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    log_a_norm = log_a - log_a.iloc[0]
    log_b_norm = log_b - log_b.iloc[0]

    spread = log_a_norm - log_b_norm
    media = spread.rolling(window=n_ancla, min_periods=n_ancla).mean()
    sigma = spread.rolling(window=n_ancla, min_periods=n_ancla).std()
    z = (spread - media) / sigma

    out = pd.DataFrame(index=idx)
    out["log_a_norm"] = log_a_norm
    out["log_b_norm"] = log_b_norm
    out["spread"] = spread
    out["media_spread"] = media
    out["sigma_spread"] = sigma
    out["z"] = z
    return out


def indicators(df_a, df_b, n_ancla, umbral_entrada, umbral_salida, max_hold):
    return _spread_z(df_a, df_b, n_ancla)


def generate_signals(df_a, df_b, n_ancla, umbral_entrada, umbral_salida, max_hold):
    ind = _spread_z(df_a, df_b, n_ancla)
    idx = ind.index
    z_vals = ind["z"].values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        if estado == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida or barras_en_pos >= max_hold:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi <= umbral_salida or barras_en_pos >= max_hold:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto