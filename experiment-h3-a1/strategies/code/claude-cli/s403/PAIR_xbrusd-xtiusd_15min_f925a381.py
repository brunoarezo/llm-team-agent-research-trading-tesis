import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (3, 20, "int"),
    "lookback": (100, 1000, "int"),
    "pct_bajo": (0.02, 0.25, "float"),
    "hold_max": (3, 40, "int"),
}


def _retorno_acumulado(df, ventana):
    log_close = np.log(df["close"])
    return log_close - log_close.shift(ventana)


def indicators(df_a, df_b, ventana, lookback, pct_bajo, hold_max):
    ret_a = _retorno_acumulado(df_a, ventana)
    ret_b = _retorno_acumulado(df_b, ventana)

    diff = ret_a - ret_b

    pct_alto = 1.0 - pct_bajo

    umbral_bajo = diff.rolling(lookback, min_periods=lookback).quantile(pct_bajo)
    umbral_alto = diff.rolling(lookback, min_periods=lookback).quantile(pct_alto)
    mediana = diff.rolling(lookback, min_periods=lookback).median()

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["umbral_bajo"] = umbral_bajo
    out["umbral_alto"] = umbral_alto
    out["mediana"] = mediana

    return out


def generate_signals(df_a, df_b, ventana, lookback, pct_bajo, hold_max):
    ind = indicators(df_a, df_b, ventana, lookback, pct_bajo, hold_max)

    diff = ind["diff"]
    umbral_bajo = ind["umbral_bajo"]
    umbral_alto = ind["umbral_alto"]
    mediana = ind["mediana"]

    valido = diff.notna() & umbral_bajo.notna() & umbral_alto.notna() & mediana.notna()

    entradas_largo = (diff < umbral_bajo) & valido
    entradas_corto = (diff > umbral_alto) & valido

    # Garantizar exclusividad mutua (por construcción no deberían solaparse,
    # pero se fuerza explícitamente para cumplir el contrato)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    n = len(diff)
    salidas_largo = pd.Series(False, index=diff.index)
    salidas_corto = pd.Series(False, index=diff.index)

    en_largo = False
    barras_en_largo = 0
    en_corto = False
    barras_en_corto = 0

    diff_vals = diff.values
    mediana_vals = mediana.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values

    for i in range(n):
        d = diff_vals[i]
        m = mediana_vals[i]
        tiene_mediana = not np.isnan(m) if m is not None else False

        if en_largo:
            barras_en_largo += 1
            salir = False
            if tiene_mediana and d >= m:
                salir = True
            elif barras_en_largo >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_largo = 0

        if en_corto:
            barras_en_corto += 1
            salir = False
            if tiene_mediana and d <= m:
                salir = True
            elif barras_en_corto >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_corto = 0

        if not en_largo and entradas_largo_vals[i]:
            en_largo = True
            barras_en_largo = 0

        if not en_corto and entradas_corto_vals[i]:
            en_corto = True
            barras_en_corto = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto