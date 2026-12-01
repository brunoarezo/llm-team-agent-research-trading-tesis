import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "canal_entrada": (15, 50, "int"),
    "canal_salida": (5, 25, "int"),
    "atr_periodo": (5, 20, "int"),
    "atr_mediana_periodo": (30, 90, "int"),
    "atr_umbral": (1.0, 2.5, "float"),
}


def _dias_evaluacion(index):
    dias = index.weekday
    return (dias == 1) | (dias == 3)


def _primera_barra_del_dia(index):
    dias_norm = pd.Series(index.normalize(), index=index)
    return dias_norm != dias_norm.shift(1)


def indicators(df, canal_entrada, canal_salida, atr_periodo, atr_mediana_periodo, atr_umbral):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()
    atr_mediana = atr.rolling(atr_mediana_periodo, min_periods=atr_mediana_periodo).median()

    canal_max_entrada = high.rolling(canal_entrada, min_periods=canal_entrada).max().shift(1)
    canal_min_salida = low.rolling(canal_salida, min_periods=canal_salida).min().shift(1)

    es_dia_evaluacion = _dias_evaluacion(df.index)
    es_primera_barra = _primera_barra_del_dia(df.index)
    barra_evaluacion = es_dia_evaluacion & es_primera_barra

    ratio_atr = atr / atr_mediana

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["ratio_atr"] = ratio_atr
    out["canal_max_entrada"] = canal_max_entrada
    out["canal_min_salida"] = canal_min_salida
    out["barra_evaluacion"] = barra_evaluacion.astype(float)

    return out


def generate_signals(df, canal_entrada, canal_salida, atr_periodo, atr_mediana_periodo, atr_umbral):
    ind = indicators(df, canal_entrada, canal_salida, atr_periodo, atr_mediana_periodo, atr_umbral)

    close = df["close"]

    ruptura = close > ind["canal_max_entrada"]
    volatilidad_ok = ind["ratio_atr"] <= atr_umbral
    es_barra_evaluacion = ind["barra_evaluacion"] == 1.0

    entries = ruptura & volatilidad_ok & es_barra_evaluacion
    entries = entries.fillna(False)

    exits = close < ind["canal_min_salida"]
    exits = exits.fillna(False)

    return entries, exits