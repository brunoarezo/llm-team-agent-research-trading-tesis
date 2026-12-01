import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "pct_bajo": (2, 25, "float"),
    "hold_max": (3, 36, "int"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, ventana, pct_bajo, hold_max):
    r = _log_ratio(df_a, df_b)

    mediana = r.rolling(window=ventana, min_periods=ventana).median()
    pct_lo = r.rolling(window=ventana, min_periods=ventana).quantile(pct_bajo / 100.0)
    pct_hi = r.rolling(window=ventana, min_periods=ventana).quantile(1.0 - pct_bajo / 100.0)

    df = pd.DataFrame(index=r.index)
    df["r"] = r
    df["mediana"] = mediana
    df["pct_lo"] = pct_lo
    df["pct_hi"] = pct_hi
    df["dist_mediana"] = r - mediana
    return df


def generate_signals(df_a, df_b, ventana, pct_bajo, hold_max):
    ind = indicators(df_a, df_b, ventana, pct_bajo, hold_max)
    r = ind["r"]
    mediana = ind["mediana"]
    pct_lo = ind["pct_lo"]
    pct_hi = ind["pct_hi"]

    n = len(r)
    entradas_largo = pd.Series(False, index=r.index)
    salidas_largo = pd.Series(False, index=r.index)
    entradas_corto = pd.Series(False, index=r.index)
    salidas_corto = pd.Series(False, index=r.index)

    valid = mediana.notna() & pct_lo.notna() & pct_hi.notna() & r.notna()

    r_vals = r.values
    med_vals = mediana.values
    lo_vals = pct_lo.values
    hi_vals = pct_hi.values
    valid_vals = valid.values

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        r_i = r_vals[i]
        med_i = med_vals[i]
        lo_i = lo_vals[i]
        hi_i = hi_vals[i]

        if estado == 0:
            if r_i < lo_i:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif r_i > hi_i:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if r_i >= med_i or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if r_i <= med_i or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto