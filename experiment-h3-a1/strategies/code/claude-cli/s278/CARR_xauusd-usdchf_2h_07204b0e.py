import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ancla_larga": (30, 150, "int"),
    "ancla_corta": (5, 40, "int"),
    "n_ctx": (2, 20, "int"),
    "umbral_chf": (0.001, 0.02, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ancla_larga, ancla_corta, n_ctx, umbral_chf, hold_max):
    close_a = df_a["close"]
    open_a = df_a["open"]
    close_b = df_b["close"]

    ma_larga = close_a.rolling(window=ancla_larga, min_periods=ancla_larga).mean()
    ma_corta = close_a.rolling(window=ancla_corta, min_periods=ancla_corta).mean()

    ret_chf = close_b.pct_change(periods=n_ctx)

    retroceso_previo = (close_a.shift(1) < open_a.shift(1)).astype(float)

    condicion_tendencia = (close_a > ma_larga).astype(float)
    condicion_chf = (ret_chf >= -umbral_chf).astype(float)

    out = pd.DataFrame(index=df_a.index)
    out["close_xauusd"] = close_a
    out["ma_larga"] = ma_larga
    out["ma_corta"] = ma_corta
    out["ret_chf_n_ctx"] = ret_chf
    out["retroceso_previo"] = retroceso_previo
    out["condicion_tendencia"] = condicion_tendencia
    out["condicion_chf"] = condicion_chf

    return out


def generate_signals(df_a, df_b, ancla_larga, ancla_corta, n_ctx, umbral_chf, hold_max):
    ind = indicators(df_a, df_b, ancla_larga, ancla_corta, n_ctx, umbral_chf, hold_max)

    close_a = df_a["close"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    cond_entrada = (
        (ind["condicion_tendencia"] == 1.0)
        & (ind["condicion_chf"] == 1.0)
        & (ind["retroceso_previo"] == 1.0)
    ).fillna(False)

    cond_salida_ma = (close_a < ind["ma_corta"]).fillna(False)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close_a.values
    ma_corta_vals = ind["ma_corta"].values
    cond_entrada_vals = cond_entrada.values
    cond_salida_vals = cond_salida_ma.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = bool(cond_salida_vals[i]) or (barras_en_posicion >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if bool(cond_entrada_vals[i]):
                entradas_largo_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    # Estrategia solo-largo sobre el spread: no se generan señales cortas.
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto