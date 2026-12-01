import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "d_n": (10, 80, "int"),
    "k": (1.0, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
    "vol_mult": (0.5, 2.0, "float"),
}


def indicators(df_a, df_b, d_n, k, hold_bars, vol_mult):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    d = ret_a - ret_b
    d_mean = d.rolling(window=d_n, min_periods=d_n).mean()
    d_std = d.rolling(window=d_n, min_periods=d_n).std()

    vol_a_mean = df_a["volume"].rolling(window=d_n, min_periods=d_n).mean()
    vol_b_mean = df_b["volume"].rolling(window=d_n, min_periods=d_n).mean()

    flujo_ok = (df_a["volume"] > vol_a_mean * vol_mult) & (
        df_b["volume"] > vol_b_mean * vol_mult
    )

    umbral_sup = k * d_std
    umbral_inf = -k * d_std

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["d_mean"] = d_mean
    out["d_std"] = d_std
    out["umbral_sup"] = umbral_sup
    out["umbral_inf"] = umbral_inf
    out["vol_a_mean"] = vol_a_mean
    out["vol_b_mean"] = vol_b_mean
    out["flujo_ok"] = flujo_ok

    return out


def generate_signals(df_a, df_b, d_n, k, hold_bars, vol_mult):
    ind = indicators(df_a, df_b, d_n, k, hold_bars, vol_mult)

    d = ind["d"]
    umbral_sup = ind["umbral_sup"]
    umbral_inf = ind["umbral_inf"]
    flujo_ok = ind["flujo_ok"]

    valid = d.notna() & umbral_sup.notna() & umbral_inf.notna()

    barato = (d < umbral_inf) & flujo_ok & valid
    caro = (d > umbral_sup) & flujo_ok & valid

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_vals = d.values
    barato_vals = barato.values
    caro_vals = caro.values

    en_largo = False
    en_corto = False
    barras_desde_entrada = 0
    d_entrada_acum = 0.0  # diferencial acumulado desde la entrada

    for i in range(n):
        di = d_vals[i]
        di_valido = not (di != di)  # not NaN

        if en_largo:
            barras_desde_entrada += 1
            if di_valido:
                d_entrada_acum += di
            cruce_cero = (di_valido) and (d_entrada_acum >= 0.0)
            if barras_desde_entrada >= hold_bars or cruce_cero:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_desde_entrada = 0
                d_entrada_acum = 0.0

        elif en_corto:
            barras_desde_entrada += 1
            if di_valido:
                d_entrada_acum += di
            cruce_cero = (di_valido) and (d_entrada_acum <= 0.0)
            if barras_desde_entrada >= hold_bars or cruce_cero:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_desde_entrada = 0
                d_entrada_acum = 0.0

        if not en_largo and not en_corto:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_desde_entrada = 0
                d_entrada_acum = 0.0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_desde_entrada = 0
                d_entrada_acum = 0.0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto