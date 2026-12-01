import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "amp_min": (0.8, 2.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, amp_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = (log_a - log_b).reindex(close_a.index)

    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - media) / desv

    long_window = lookback * 4
    desv_mediana_larga = desv.rolling(window=long_window, min_periods=long_window).median()

    amp_ratio = desv / desv_mediana_larga
    filtro_amplitud = amp_ratio >= amp_min

    out = pd.DataFrame(index=close_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_larga"] = desv_mediana_larga
    out["amp_ratio"] = amp_ratio
    out["filtro_amplitud"] = filtro_amplitud

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, amp_min, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, amp_min, hold_max)

    z = ind["z"]
    filtro = ind["filtro_amplitud"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()

    valid = ~np.isnan(z_vals)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ent_largo_arr = np.zeros(n, dtype=bool)
    sal_largo_arr = np.zeros(n, dtype=bool)
    ent_corto_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        fi = bool(filtro_vals[i]) if not np.isnan(filtro_vals[i]) else False

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                sal_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                sal_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if fi and zi < -z_entry:
                ent_largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
            elif fi and zi > z_entry:
                ent_corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo_arr, index=idx)
    salidas_largo = pd.Series(sal_largo_arr, index=idx)
    entradas_corto = pd.Series(ent_corto_arr, index=idx)
    salidas_corto = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto