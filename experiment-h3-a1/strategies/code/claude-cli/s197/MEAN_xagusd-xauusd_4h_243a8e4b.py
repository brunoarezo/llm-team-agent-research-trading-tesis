import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 200, "int"),
    "k": (1.0, 3.5, "float"),
    "m": (2, 30, "int"),
    "umbral_oro": (0.001, 0.03, "float"),
    "hold_max": (3, 60, "int"),
}


def indicators(df_a, df_b, n, k, m, umbral_oro, hold_max):
    # df_a = xagusd, df_b = xauusd
    close_ag = df_a["close"]
    close_au = df_b["close"]

    media_ag = close_ag.rolling(window=n, min_periods=n).mean()
    std_ag = close_ag.rolling(window=n, min_periods=n).std()
    banda_inferior = media_ag - k * std_ag

    retorno_au_m = close_au.pct_change(periods=m)

    extension_bajista_ag = close_ag < banda_inferior
    oro_no_confirma = retorno_au_m > -umbral_oro

    out = pd.DataFrame(index=df_a.index)
    out["close_xagusd"] = close_ag
    out["media_movil_xagusd"] = media_ag
    out["desv_tipica_xagusd"] = std_ag
    out["banda_inferior_xagusd"] = banda_inferior
    out["retorno_m_xauusd"] = retorno_au_m
    out["extension_bajista_ag"] = extension_bajista_ag
    out["oro_no_confirma"] = oro_no_confirma

    return out


def generate_signals(df_a, df_b, n, k, m, umbral_oro, hold_max):
    ind = indicators(df_a, df_b, n, k, m, umbral_oro, hold_max)

    close_ag = df_a["close"]
    media_ag = ind["media_movil_xagusd"]

    condicion_entrada = ind["extension_bajista_ag"] & ind["oro_no_confirma"]
    condicion_entrada = condicion_entrada.fillna(False)

    condicion_reversion = (close_ag > media_ag).fillna(False)

    n_bars = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_entrada_vals = condicion_entrada.values
    cond_reversion_vals = condicion_reversion.values

    for i in range(n_bars):
        if not en_posicion:
            if cond_entrada_vals[i]:
                entradas_largo.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = cond_reversion_vals[i]
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_largo.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    # Estrategia solo-larga sobre el spread: no hay patas cortas
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto