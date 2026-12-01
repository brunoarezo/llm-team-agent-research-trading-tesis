import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "min_amp_pips": (5.0, 80.0, "float"),
    "hold_max": (6, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, min_amp_pips, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (r - media) / desv.replace(0.0, np.nan)

    # Distancia absoluta del residuo respecto a su media, expresada en pips
    # del ratio (aproximación: 1 pip = 0.0001 en el ratio log ~ precio).
    amp_pips = (r - media).abs() / 0.0001

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["amp_pips"] = amp_pips

    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, min_amp_pips, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, min_amp_pips, hold_max)
    z = ind["z"]
    amp_pips = ind["amp_pips"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    amp_vals = amp_pips.to_numpy()

    valid = ~np.isnan(z_vals) & ~np.isnan(amp_vals)

    cond_barato = valid & (z_vals <= -z_entry) & (amp_vals > min_amp_pips)
    cond_caro = valid & (z_vals >= z_entry) & (amp_vals > min_amp_pips)
    cond_reversion = valid & (np.abs(z_vals) <= z_exit)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if cond_reversion[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cond_reversion[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if cond_barato[i]:
                entradas_largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
            elif cond_caro[i]:
                entradas_corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto