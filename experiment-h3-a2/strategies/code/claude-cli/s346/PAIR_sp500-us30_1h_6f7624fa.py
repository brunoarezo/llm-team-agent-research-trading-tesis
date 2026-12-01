import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_corto": (5, 40, "int"),
    "n_largo": (60, 300, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "hold_max": (10, 200, "int"),
}


def _residuo(df_a, df_b, n_corto, n_largo):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx].sort_index()
    close_b = close_b.loc[idx].sort_index()

    ratio = np.log(close_a) - np.log(close_b)

    media_corta = ratio.rolling(window=n_corto, min_periods=n_corto).mean()
    media_larga = ratio.rolling(window=n_largo, min_periods=n_largo).mean()

    dev_corto = ratio - media_corta
    dev_largo = ratio - media_larga
    resid = dev_corto - dev_largo

    std_resid = resid.rolling(window=n_largo, min_periods=n_largo).std()
    z = resid / std_resid.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["media_corta"] = media_corta
    out["media_larga"] = media_larga
    out["dev_corto"] = dev_corto
    out["dev_largo"] = dev_largo
    out["resid"] = resid
    out["std_resid"] = std_resid
    out["z"] = z
    return out


def indicators(df_a, df_b, n_corto, n_largo, z_in, z_out, hold_max):
    out = _residuo(df_a, df_b, n_corto, n_largo)
    out["z_in"] = z_in
    out["z_out"] = z_out
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, n_corto, n_largo, z_in, z_out, hold_max):
    ind = _residuo(df_a, df_b, n_corto, n_largo)
    idx = ind.index
    z = ind["z"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0=flat, 1=largo spread, -1=corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    for i in range(len(idx)):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi <= -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto