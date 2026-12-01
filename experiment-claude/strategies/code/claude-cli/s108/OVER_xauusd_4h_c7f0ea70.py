import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fin_semana_horas": (24.0, 72.0, "float"),
    "ultimas_n": (2, 10, "int"),
    "umbral_caida": (0.005, 0.05, "float"),
    "salida_bars": (1, 10, "int"),
}

# Duración fija de una barra en horas (timeframe de la estrategia = 4h).
# No es un parámetro libre: no se optimiza, es una propiedad estructural
# del marco temporal, no de los datos.
_BARRA_HORAS = 4


def _es_reapertura(df, fin_semana_horas):
    """
    Primera barra tras un hueco temporal > fin_semana_horas.
    Usa exclusivamente el timestamp de la barra actual y el de la barra
    ANTERIOR (diff() por defecto es hacia atrás: t[i] - t[i-1]), por lo
    tanto no consulta ninguna barra futura.
    """
    idx = df.index.to_series()
    diff_horas = idx.diff().dt.total_seconds() / 3600.0
    es_reapertura = diff_horas > fin_semana_horas
    es_reapertura = es_reapertura.fillna(False)
    return diff_horas, es_reapertura


def _es_pre_hueco(df):
    """
    Última barra con datos del viernes, es decir la barra cuyo cierre cae
    en viernes y a la que, sumándole la duración fija de una barra, se
    cruza a otro día de la semana (sábado). Esto se calcula sumando una
    duración FIJA (_BARRA_HORAS) al propio timestamp de la barra actual:
    es aritmética de calendario sobre un dato que la barra actual YA
    conoce (su propia fecha), no una lectura de la barra siguiente del
    DataFrame. No hay shift(-1) ni acceso a filas futuras.
    """
    idx = df.index
    dow_actual = idx.dayofweek
    proyeccion = idx + pd.Timedelta(hours=_BARRA_HORAS)
    dow_proyectado = proyeccion.dayofweek
    es_viernes = dow_actual == 4
    cruza_a_otro_dia = dow_proyectado != 4
    es_pre_hueco = pd.Series(es_viernes & cruza_a_otro_dia, index=df.index)
    return es_pre_hueco


def indicators(df, fin_semana_horas, ultimas_n, umbral_caida, salida_bars):
    diff_horas, es_reapertura = _es_reapertura(df, fin_semana_horas)
    es_pre_hueco = _es_pre_hueco(df)

    retorno_reciente = df["close"].pct_change(periods=ultimas_n)
    retorno_reciente = retorno_reciente.fillna(0.0)

    salida_marcada = es_reapertura.shift(salida_bars - 1, fill_value=False)

    out = pd.DataFrame(index=df.index)
    out["diff_horas"] = diff_horas
    out["retorno_reciente"] = retorno_reciente
    out["es_reapertura"] = es_reapertura.astype(float)
    out["es_pre_hueco"] = es_pre_hueco.astype(float)
    out["salida_marcada"] = salida_marcada.astype(float)
    return out


def generate_signals(df, fin_semana_horas, ultimas_n, umbral_caida, salida_bars):
    _, es_reapertura = _es_reapertura(df, fin_semana_horas)
    es_pre_hueco = _es_pre_hueco(df)

    retorno_reciente = df["close"].pct_change(periods=ultimas_n)
    retorno_reciente = retorno_reciente.fillna(0.0)

    filtro_calma = retorno_reciente > -umbral_caida

    entries = (es_pre_hueco & filtro_calma).fillna(False)

    # La salida cae "salida_bars" barras después de la reapertura semanal.
    # shift(k) con k = salida_bars - 1 >= 0 desplaza hacia ADELANTE en el
    # tiempo (usa datos de k barras atrás), por lo que solo emplea
    # información pasada o presente, nunca futura.
    exits = es_reapertura.shift(salida_bars - 1, fill_value=False)
    exits = exits.fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits