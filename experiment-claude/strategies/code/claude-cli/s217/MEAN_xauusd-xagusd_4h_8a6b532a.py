import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (60, 500, "int"),
    "k_entry": (1.2, 4.0, "float"),
    "k_exit": (0.1, 1.0, "float"),
    "hold_max": (6, 60, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}


def _compute_core(df_a, df_b, lookback, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).reindex(df_a.index)

    nivel = r.rolling(lookback, min_periods=lookback).median()
    diffs = r.diff()
    disp_base = diffs.rolling(lookback, min_periods=lookback).std()
    dispersion = disp_base * np.sqrt(float(hold_max))

    disp_mediana = dispersion.rolling(250, min_periods=250).median()

    return r, nivel, dispersion, disp_mediana


def indicators(df_a, df_b, lookback, k_entry, k_exit, hold_max, vol_cap):
    r, nivel, dispersion, disp_mediana = _compute_core(df_a, df_b, lookback, hold_max)

    dist = r - nivel
    dist_norm = dist / dispersion.replace(0.0, np.nan)
    vol_ratio = dispersion / disp_mediana.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_ratio": r,
            "nivel": nivel,
            "dispersion": dispersion,
            "disp_mediana": disp_mediana,
            "vol_ratio": vol_ratio,
            "distancia": dist,
            "distancia_norm": dist_norm,
            "banda_entry_sup": nivel + k_entry * dispersion,
            "banda_entry_inf": nivel - k_entry * dispersion,
            "banda_exit": k_exit * dispersion,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, k_entry, k_exit, hold_max, vol_cap):
    ind = indicators(df_a, df_b, lookback, k_entry, k_exit, hold_max, vol_cap)

    r = ind["log_ratio"]
    nivel = ind["nivel"]
    dispersion = ind["dispersion"]
    vol_ratio = ind["vol_ratio"]

    valido = r.notna() & nivel.notna() & dispersion.notna() & vol_ratio.notna() & (dispersion > 0)
    filtro_vol = vol_ratio <= vol_cap

    barato = valido & filtro_vol & (r <= nivel - k_entry * dispersion)
    caro = valido & filtro_vol & (r >= nivel + k_entry * dispersion)

    cerca_nivel = valido & (dispersion > 0) & ((r - nivel).abs() <= k_exit * dispersion)

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    barato_arr = barato.to_numpy()
    caro_arr = caro.to_numpy()
    cerca_arr = cerca_nivel.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if cerca_arr[i] or barras_en_pos >= hold_max:
                sl[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cerca_arr[i] or barras_en_pos >= hold_max:
                sc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if barato_arr[i]:
                el[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro_arr[i]:
                ec[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto