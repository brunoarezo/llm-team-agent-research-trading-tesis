import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "vol_min": (0.5, 1.5, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, vol_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=n_z, min_periods=n_z).mean()
    desv = log_spread.rolling(window=n_z, min_periods=n_z).std()

    z_score = (log_spread - media) / desv

    desv_mediana = desv.rolling(window=250, min_periods=1).median()
    vol_ratio = desv / desv_mediana

    out = pd.DataFrame(index=log_spread.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desv"] = desv
    out["z_score"] = z_score
    out["desv_mediana"] = desv_mediana
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, vol_min, hold_max):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, vol_min, hold_max)

    z = ind["z_score"]
    vol_ok = ind["vol_ratio"] > vol_min

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_ok_vals[i]

        if np.isnan(zi):
            continue

        if en_largo:
            barras_en_pos += 1
            if zi >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if zi <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        if vi and zi < -z_entrada:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif vi and zi > z_entrada:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto