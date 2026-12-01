import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "vol_n": (10, 100, "int"),
    "k": (1.0, 3.0, "float"),
    "retrace_frac": (0.3, 0.9, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, vol_n, k, retrace_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(lookback).mean()
    d = s - media

    ds = s.diff()
    rv = ds.rolling(vol_n).std() * np.sqrt(lookback)

    umbral_barato = -k * rv
    umbral_caro = k * rv

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["d"] = d
    out["rv"] = rv
    out["umbral_barato"] = umbral_barato
    out["umbral_caro"] = umbral_caro

    return out


def generate_signals(df_a, df_b, lookback, vol_n, k, retrace_frac, hold_max):
    ind = indicators(df_a, df_b, lookback, vol_n, k, retrace_frac, hold_max)
    d = ind["d"]
    rv = ind["rv"]

    n = len(d)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = d.notna() & rv.notna() & (rv > 0)

    umbral_barato = -k * rv
    umbral_caro = k * rv

    d_vals = d.values
    rv_vals = rv.values
    valido_vals = valido.values
    umbral_barato_vals = umbral_barato.values
    umbral_caro_vals = umbral_caro.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    d_entrada = 0.0
    barras_en_pos = 0

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            continue

        di = d_vals[i]

        if posicion == 0:
            if di < umbral_barato_vals[i]:
                posicion = 1
                d_entrada = di
                barras_en_pos = 0
                entradas_largo_vals[i] = True
            elif di > umbral_caro_vals[i]:
                posicion = -1
                d_entrada = di
                barras_en_pos = 0
                entradas_corto_vals[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            objetivo = (1.0 - retrace_frac) * abs(d_entrada)
            if abs(di) <= objetivo or barras_en_pos >= hold_max:
                salidas_largo_vals[i] = True
                posicion = 0
        elif posicion == -1:
            barras_en_pos += 1
            objetivo = (1.0 - retrace_frac) * abs(d_entrada)
            if abs(di) <= objetivo or barras_en_pos >= hold_max:
                salidas_corto_vals[i] = True
                posicion = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto