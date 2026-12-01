import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (60, 400, "int"),
    "r_entrada": (1.0, 4.0, "float"),
    "r_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
    "act_max": (1.5, 5.0, "float"),
}


def _robust_z(d, lookback):
    mediana = d.rolling(lookback, min_periods=lookback).median()
    abs_dev = (d - mediana).abs()
    mad = abs_dev.rolling(lookback, min_periods=lookback).median()
    mad_safe = mad.replace(0, np.nan)
    r = (d - mediana) / (1.4826 * mad_safe)
    return r, mediana, mad


def indicators(df_a, df_b, lookback, r_entrada, r_salida, hold_max, act_max):
    d = df_a["close"] - df_b["close"]
    r, mediana, mad = _robust_z(d, lookback)

    actividad = df_a["volume"].fillna(0) + df_b["volume"].fillna(0)
    act_mediana = actividad.rolling(100, min_periods=100).median()
    act_ratio = actividad / act_mediana.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = d
    out["mediana_spread"] = mediana
    out["mad_spread"] = mad
    out["r"] = r
    out["actividad"] = actividad
    out["act_mediana"] = act_mediana
    out["act_ratio"] = act_ratio
    return out


def generate_signals(df_a, df_b, lookback, r_entrada, r_salida, hold_max, act_max):
    ind = indicators(df_a, df_b, lookback, r_entrada, r_salida, hold_max, act_max)
    r = ind["r"]
    act_ratio = ind["act_ratio"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    r_vals = r.to_numpy()
    act_vals = act_ratio.to_numpy()

    valido = ~np.isnan(r_vals) & ~np.isnan(act_vals)

    cond_entrada_largo = valido & (r_vals < -r_entrada) & (act_vals <= act_max)
    cond_entrada_corto = valido & (r_vals > r_entrada) & (act_vals <= act_max)
    cond_salida_r = valido & (np.abs(r_vals) < r_salida)

    en_largo_np = np.zeros(n, dtype=bool)
    en_corto_np = np.zeros(n, dtype=bool)
    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            salir = cond_salida_r[i] or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo_np[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = cond_salida_r[i] or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto_np[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cond_entrada_largo[i]:
                entradas_largo_np[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_entrada_corto[i]:
                entradas_corto_np[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto