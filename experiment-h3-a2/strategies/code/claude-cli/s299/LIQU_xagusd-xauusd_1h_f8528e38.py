import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (2, 24, "int"),
    "desv_win": (20, 200, "int"),
    "k": (1.0, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, n, desv_win, k, vol_mult, hold_max):
    n = int(n)
    desv_win = int(desv_win)
    hold_max = int(hold_max)

    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(n)
    ret_b = log_b - log_b.shift(n)

    rel = ret_a - ret_b

    media_rel = rel.rolling(desv_win, min_periods=desv_win).mean()
    desv_rel = rel.rolling(desv_win, min_periods=desv_win).std()

    z_rel = (rel - media_rel) / desv_rel

    vol_a = df_a["volume"]
    vol_mediana = vol_a.rolling(desv_win, min_periods=desv_win).median()
    vol_ratio = vol_a / vol_mediana

    umbral_sup = k * desv_rel
    umbral_inf = -k * desv_rel

    out = pd.DataFrame(index=df_a.index)
    out["rel"] = rel
    out["media_rel"] = media_rel
    out["desv_rel"] = desv_rel
    out["z_rel"] = z_rel
    out["vol_ratio"] = vol_ratio
    out["umbral_sup"] = umbral_sup
    out["umbral_inf"] = umbral_inf

    return out


def generate_signals(df_a, df_b, n, desv_win, k, vol_mult, hold_max):
    n = int(n)
    desv_win = int(desv_win)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, n, desv_win, k, vol_mult, hold_max)

    rel = ind["rel"]
    umbral_inf = ind["umbral_inf"]
    umbral_sup = ind["umbral_sup"]
    vol_ratio = ind["vol_ratio"]

    valid = rel.notna() & umbral_inf.notna() & umbral_sup.notna() & vol_ratio.notna()

    cond_vol = vol_ratio > vol_mult

    cond_barato = (rel < umbral_inf) & cond_vol & valid
    cond_caro = (rel > umbral_sup) & cond_vol & valid

    idx = df_a.index
    n_bars = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    rel_vals = rel.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values

    en_largo = False
    en_corto = False
    barras_en_pos = 0
    signo_prev = 0  # signo de rel en la barra anterior, para detectar cruce por cero

    for i in range(n_bars):
        r = rel_vals[i]
        signo_actual = 0
        if not np.isnan(r):
            if r > 0:
                signo_actual = 1
            elif r < 0:
                signo_actual = -1

        cruce_cero = (signo_prev != 0 and signo_actual != 0 and signo_prev != signo_actual)

        if en_largo:
            barras_en_pos += 1
            if cruce_cero or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cruce_cero or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if cond_barato_vals[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif cond_caro_vals[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

        if signo_actual != 0:
            signo_prev = signo_actual

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto