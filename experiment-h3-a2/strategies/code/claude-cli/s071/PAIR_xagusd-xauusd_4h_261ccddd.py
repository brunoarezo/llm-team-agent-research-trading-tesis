import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (2, 12, "int"),
    "std_n": (10, 100, "int"),
    "k": (1.0, 3.5, "float"),
    "hold_max": (3, 40, "int"),
}


def _log_ret_n(close, n_barras):
    log_close = np.log(close)
    return log_close - log_close.shift(n_barras)


def indicators(df_a, df_b, n_barras, std_n, k, hold_max):
    r_ag = _log_ret_n(df_a["close"], n_barras)
    r_au = _log_ret_n(df_b["close"], n_barras)

    diff = r_ag - r_au
    std = diff.rolling(window=std_n, min_periods=std_n).std(ddof=0)

    upper = k * std
    lower = -k * std

    out = pd.DataFrame(index=df_a.index)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["diff"] = diff
    out["std"] = std
    out["upper"] = upper
    out["lower"] = lower
    return out


def generate_signals(df_a, df_b, n_barras, std_n, k, hold_max):
    ind = indicators(df_a, df_b, n_barras, std_n, k, hold_max)
    diff = ind["diff"]
    upper = ind["upper"]
    lower = ind["lower"]

    valid = diff.notna() & upper.notna() & lower.notna()

    barato = valid & (diff <= lower)
    caro = valid & (diff >= upper)

    diff_prev = diff.shift(1)
    cruza_cero_desde_abajo = valid & (diff_prev < 0) & (diff >= 0)
    cruza_cero_desde_arriba = valid & (diff_prev > 0) & (diff <= 0)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            salir = bool(cruza_cero_desde_abajo.iloc[i]) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = bool(cruza_cero_desde_arriba.iloc[i]) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if bool(barato.iloc[i]):
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif bool(caro.iloc[i]):
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto