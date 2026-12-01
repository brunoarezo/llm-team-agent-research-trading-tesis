import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (3, 30, "int"),
    "vol_n": (20, 120, "int"),
    "umbral": (0.5, 3.0, "float"),
    "hold_max": (5, 80, "int"),
}


def _norm_ret(df, ret_n, vol_n):
    log_close = np.log(df["close"])
    ret_acum = log_close - log_close.shift(ret_n)
    log_ret_1 = log_close - log_close.shift(1)
    vol = log_ret_1.rolling(vol_n).std()
    return ret_acum / vol


def indicators(df_a, df_b, ret_n, vol_n, umbral, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    r_a = _norm_ret(a, ret_n, vol_n)
    r_b = _norm_ret(b, ret_n, vol_n)

    d = r_a - r_b

    out = pd.DataFrame(index=idx)
    out["ret_norm_a"] = r_a
    out["ret_norm_b"] = r_b
    out["d"] = d
    out["umbral_sup"] = umbral
    out["umbral_inf"] = -umbral
    return out


def generate_signals(df_a, df_b, ret_n, vol_n, umbral, hold_max):
    ind = indicators(df_a, df_b, ret_n, vol_n, umbral, hold_max)
    idx = ind.index

    d = ind["d"]
    d_prev = d.shift(1)

    valid = d.notna() & d_prev.notna()

    cruza_cero_arriba = valid & (d_prev < 0) & (d >= 0)
    cruza_cero_abajo = valid & (d_prev > 0) & (d <= 0)

    entradas_largo = valid & (d < -umbral)
    entradas_corto = valid & (d > umbral)

    # Salida por cruce de cero: para posición larga del spread (D negativo -> vuelve a >=0),
    # para posición corta del spread (D positivo -> vuelve a <=0).
    salidas_largo = cruza_cero_arriba
    salidas_corto = cruza_cero_abajo

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    entradas_largo = entradas_largo.reindex(idx, fill_value=False)
    salidas_largo = salidas_largo.reindex(idx, fill_value=False)
    entradas_corto = entradas_corto.reindex(idx, fill_value=False)
    salidas_corto = salidas_corto.reindex(idx, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto