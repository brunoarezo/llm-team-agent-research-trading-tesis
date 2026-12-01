import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (5, 60, "int"),
    "umbral_d": (0.0015, 0.02, "float"),
    "salida_d": (-0.003, 0.003, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, k, umbral_d, salida_d, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_wti = np.log(close_a / close_a.shift(k))
    r_brent = np.log(close_b / close_b.shift(k))
    d = r_wti - r_brent

    out = pd.DataFrame(index=df_a.index)
    out["r_wti"] = r_wti
    out["r_brent"] = r_brent
    out["d"] = d
    out["umbral_d"] = umbral_d
    out["salida_d"] = salida_d
    return out


def generate_signals(df_a, df_b, k, umbral_d, salida_d, hold_max):
    ind = indicators(df_a, df_b, k, umbral_d, salida_d, hold_max)
    d = ind["d"]
    r_brent = ind["r_brent"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = d.notna() & r_brent.notna()

    in_position = False
    bars_in_pos = 0

    d_vals = d.values
    rb_vals = r_brent.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            if valid_vals[i] and d_vals[i] < -umbral_d and rb_vals[i] > 0:
                entradas_largo.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            cond_reversion = valid_vals[i] and d_vals[i] >= salida_d
            cond_tiempo = bars_in_pos >= hold_max
            if cond_reversion or cond_tiempo:
                salidas_largo.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto