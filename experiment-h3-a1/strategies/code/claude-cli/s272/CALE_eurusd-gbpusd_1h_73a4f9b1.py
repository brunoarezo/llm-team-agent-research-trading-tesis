import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ultimas_n": (5, 60, "int"),
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (0, 23, "int"),
    "dia_salida": (0, 4, "int"),
}


def _spread_ratio(df_a, df_b):
    return df_a["close"] / df_b["close"]


def indicators(df_a, df_b, ultimas_n, dia_entrada, hora_entrada, dia_salida):
    idx = df_a.index.intersection(df_b.index)
    ratio = _spread_ratio(df_a.loc[idx], df_b.loc[idx])

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    ratio_prev = ratio.shift(1)
    ret_acum_prev = (ratio_prev / ratio_prev.shift(ultimas_n)) - 1.0

    es_barra_entrada = (dow == dia_entrada) & (hour == hora_entrada)
    es_barra_salida = (dow == dia_salida) & (hour == hora_entrada)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["ret_acum_prev"] = ret_acum_prev
    out["es_barra_entrada"] = es_barra_entrada
    out["es_barra_salida"] = es_barra_salida
    return out


def generate_signals(df_a, df_b, ultimas_n, dia_entrada, hora_entrada, dia_salida):
    ind = indicators(df_a, df_b, ultimas_n, dia_entrada, hora_entrada, dia_salida)

    idx = ind.index
    ret_prev = ind["ret_acum_prev"]
    es_entrada = ind["es_barra_entrada"]
    es_salida = ind["es_barra_salida"]

    valido = ret_prev.notna()

    entradas_largo = es_entrada & valido & (ret_prev < 0)
    entradas_corto = es_entrada & valido & (ret_prev > 0)

    # Si dia_salida coincide con dia_entrada y misma hora, evitar auto-conflicto:
    # las salidas nunca deben solaparse con una entrada nueva en la misma barra.
    salidas_largo = es_salida.copy()
    salidas_corto = es_salida.copy()

    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    entradas_largo = entradas_largo.reindex(idx, fill_value=False)
    salidas_largo = salidas_largo.reindex(idx, fill_value=False)
    entradas_corto = entradas_corto.reindex(idx, fill_value=False)
    salidas_corto = salidas_corto.reindex(idx, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto