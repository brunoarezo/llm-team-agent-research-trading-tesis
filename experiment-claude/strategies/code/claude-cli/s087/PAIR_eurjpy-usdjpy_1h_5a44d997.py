import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "vol_n": (5, 60, "int"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, vol_n, vol_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv.replace(0.0, np.nan)

    ret_ratio = log_ratio.diff()
    vol_real = ret_ratio.rolling(vol_n, min_periods=vol_n).std()
    vol_mediana = vol_real.rolling(100, min_periods=100).median()
    vol_rel = vol_real / vol_mediana.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_real"] = vol_real
    out["vol_mediana"] = vol_mediana
    out["vol_rel"] = vol_rel

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, vol_n, vol_max, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, vol_n, vol_max, hold_max)
    z = ind["z"]
    vol_rel = ind["vol_rel"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & vol_rel.notna()
    z_arr = z.to_numpy()
    valid_arr = valid.to_numpy()
    vol_rel_arr = vol_rel.to_numpy()

    regimen_ok = valid_arr & (vol_rel_arr <= vol_max)

    barato = regimen_ok & (z_arr <= -z_entrada)
    caro = regimen_ok & (z_arr >= z_entrada)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            if en_largo:
                barras_en_pos += 1
            elif en_corto:
                barras_en_pos += 1
            continue

        if en_largo:
            barras_en_pos += 1
            cruzo_cero = z_arr[i] >= 0.0
            if cruzo_cero or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            cruzo_cero = z_arr[i] <= 0.0
            if cruzo_cero or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if barato[i]:
                entradas_largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro[i]:
                entradas_corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto