import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "umbral_pico": (1.3, 3.0, "float"),
    "k_barras": (2, 20, "int"),
    "umbral_disloc": (0.2, 2.0, "float"),
    "recup": (0.3, 0.9, "float"),
}


def _tics_rel(volume, n_vol):
    vol = volume.astype(float).copy()
    media = vol.rolling(window=n_vol, min_periods=n_vol).mean().shift(1)
    tics_rel = vol / media
    return tics_rel


def indicators(df_a, df_b, n_vol, umbral_pico, k_barras, umbral_disloc, recup):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx].copy()
    b = df_b.loc[idx].copy()

    ret_a = a["close"].pct_change()
    ret_b = b["close"].pct_change()
    ret_rel = (ret_a - ret_b)

    tics_rel_a = _tics_rel(a["volume"], n_vol)
    tics_rel_b = _tics_rel(b["volume"], n_vol)

    ret_rel_cum_k = ret_rel.rolling(window=k_barras, min_periods=k_barras).sum()

    pico_a = tics_rel_a > umbral_pico
    pico_b = tics_rel_b > umbral_pico
    no_pico_a = tics_rel_a < 1.0
    no_pico_b = tics_rel_b < 1.0

    out = pd.DataFrame(index=idx)
    out["ret_rel"] = ret_rel
    out["ret_rel_cum_k"] = ret_rel_cum_k
    out["tics_rel_a"] = tics_rel_a
    out["tics_rel_b"] = tics_rel_b
    out["pico_a"] = pico_a
    out["pico_b"] = pico_b
    out["no_pico_a"] = no_pico_a
    out["no_pico_b"] = no_pico_b

    return out


def generate_signals(df_a, df_b, n_vol, umbral_pico, k_barras, umbral_disloc, recup):
    ind = indicators(df_a, df_b, n_vol, umbral_pico, k_barras, umbral_disloc, recup)
    idx = ind.index
    n = len(idx)

    umbral_disloc_frac = umbral_disloc / 100.0
    recup_frac = recup

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    pico_a = ind["pico_a"].to_numpy()
    pico_b = ind["pico_b"].to_numpy()
    no_pico_a = ind["no_pico_a"].to_numpy()
    no_pico_b = ind["no_pico_b"].to_numpy()
    ret_rel_cum_k = ind["ret_rel_cum_k"].to_numpy()
    ret_rel = ind["ret_rel"].to_numpy()

    valid = ~np.isnan(ret_rel_cum_k)

    entrada_long_cond = valid & pico_a & (~pico_b) & (ret_rel_cum_k < -umbral_disloc_frac)
    entrada_short_cond = valid & pico_b & (~pico_a) & (ret_rel_cum_k > umbral_disloc_frac)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    entrada_idx = -1
    desplazamiento_entrada = 0.0
    hold_max = max(k_barras * 3, n_vol)

    for i in range(n):
        if not en_largo and not en_corto:
            if entrada_long_cond[i]:
                en_largo = True
                entrada_idx = i
                desplazamiento_entrada = ret_rel_cum_k[i]
                entradas_largo_arr[i] = True
            elif entrada_short_cond[i]:
                en_corto = True
                entrada_idx = i
                desplazamiento_entrada = ret_rel_cum_k[i]
                entradas_corto_arr[i] = True
        elif en_largo:
            barras_en_pos = i - entrada_idx
            recup_actual = ret_rel_cum_k[i] - desplazamiento_entrada
            objetivo = recup_frac * (-desplazamiento_entrada)
            cond_recup = (not np.isnan(ret_rel_cum_k[i])) and recup_actual >= objetivo
            cond_fin_pico = no_pico_a[i]
            cond_hold = barras_en_pos >= hold_max
            if cond_recup or cond_fin_pico or cond_hold:
                salidas_largo_arr[i] = True
                en_largo = False
                entrada_idx = -1
        elif en_corto:
            barras_en_pos = i - entrada_idx
            recup_actual = desplazamiento_entrada - ret_rel_cum_k[i]
            objetivo = recup_frac * desplazamiento_entrada
            cond_recup = (not np.isnan(ret_rel_cum_k[i])) and recup_actual >= objetivo
            cond_fin_pico = no_pico_b[i]
            cond_hold = barras_en_pos >= hold_max
            if cond_recup or cond_fin_pico or cond_hold:
                salidas_corto_arr[i] = True
                en_corto = False
                entrada_idx = -1

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto