import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_win, z_entrada, z_salida, vol_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(z_win).mean()
    std = log_ratio.rolling(z_win).std()

    z_score = (log_ratio - media) / std

    std_mediana_250 = std.rolling(250, min_periods=1).median()
    vol_ratio = std / std_mediana_250

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["std"] = std
    out["z_score"] = z_score
    out["std_mediana_250"] = std_mediana_250
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, vol_max, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entrada, z_salida, vol_max, hold_max)

    z_score = ind["z_score"]
    vol_ratio = ind["vol_ratio"]

    filtro_vol = vol_ratio <= vol_max

    entradas_largo = (z_score < -z_entrada) & filtro_vol
    entradas_corto = (z_score > z_entrada) & filtro_vol

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    z_valid = z_score.fillna(0.0)

    salidas_largo_z = z_valid >= -z_salida
    salidas_corto_z = z_valid <= z_salida

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    el_arr = entradas_largo.values
    ec_arr = entradas_corto.values
    sl_z_arr = salidas_largo_z.values
    sc_z_arr = salidas_corto_z.values

    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if sl_z_arr[i] or barras_en_pos >= hold_max:
                sal_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if sc_z_arr[i] or barras_en_pos >= hold_max:
                sal_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if el_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif ec_arr[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sal_largo_arr, index=idx)
    salidas_corto = pd.Series(sal_corto_arr, index=idx)

    entradas_largo = entradas_largo & (~entradas_corto)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto