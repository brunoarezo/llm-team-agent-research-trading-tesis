import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "s_min": (0.0002, 0.006, "float"),
    "h_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, s_min, h_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / sigma

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["zscore"] = zscore
    out["s_min"] = s_min
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, s_min, h_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, s_min, h_max)
    idx = ind.index

    zscore = ind["zscore"]
    sigma = ind["sigma"]

    # Filtro de dispersión mínima: exige que el residuo (en unidades de
    # log-cociente) supere un suelo absoluto, independiente del propio
    # z-score, para no contradecir la condición de entrada por umbral.
    dispersion_ok = sigma > s_min
    valid = (~zscore.isna()) & (~sigma.isna())

    raw_entrada_largo = (zscore <= -z_entrada) & dispersion_ok & valid
    raw_entrada_corto = (zscore >= z_entrada) & dispersion_ok & valid

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.values
    rel_vals = raw_entrada_largo.values
    rec_vals = raw_entrada_corto.values
    valid_vals = valid.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(len(idx)):
        if not valid_vals[i]:
            continue

        z_i = z_vals[i]

        if position == 0:
            if rel_vals[i]:
                position = 1
                bars_in_pos = 0
                entradas_largo.iloc[i] = True
            elif rec_vals[i]:
                position = -1
                bars_in_pos = 0
                entradas_corto.iloc[i] = True
        elif position == 1:
            bars_in_pos += 1
            if z_i >= -z_salida or bars_in_pos >= h_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z_i <= z_salida or bars_in_pos >= h_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto