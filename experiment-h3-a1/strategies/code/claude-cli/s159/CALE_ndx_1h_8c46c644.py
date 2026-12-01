import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_ini": (0, 4, "int"),        # día de la semana inicial del rango elegible (0=lunes ... 4=viernes)
    "dia_fin": (0, 4, "int"),        # día de la semana final del rango elegible
    "umbral_ret": (0.1, 2.0, "float"),  # múltiplo del ATR que debe superar el retorno acumulado de la sesión
    "atr_n": (5, 30, "int"),         # nº de barras para el ATR
    "hold_bars": (1, 10, "int"),     # nº de barras que se mantiene la posición tras la entrada
}


def _session_hours(df):
    """
    Determina, a partir de los propios timestamps del histórico, la hora fija
    de apertura y la hora fija de cierre de la sesión de contado (p.ej. 9:30
    y 16:00 ET en NDX). No es un parámetro libre: es una constante de
    calendario del mercado, igual para todo el histórico. Se deriva una sola
    vez de los metadatos de fecha/hora del índice (no de precios ni de
    retornos futuros), tomando la hora más frecuente de la primera y de la
    última barra de cada día de sesión. Esto es equivalente a "hardcodear"
    el horario oficial del mercado y no introduce información futura sobre
    el movimiento de precio.
    """
    day_key = df.index.normalize()
    hour_of_bar = pd.Series(df.index.hour, index=df.index)
    first_hour = hour_of_bar.groupby(day_key).transform("first")
    last_hour = hour_of_bar.groupby(day_key).transform("last")
    hora_apertura = int(first_hour.mode(dropna=True).iloc[0])
    hora_cierre = int(last_hour.mode(dropna=True).iloc[0])
    return hora_apertura, hora_cierre


def indicators(df, dia_ini, dia_fin, umbral_ret, atr_n, hold_bars):
    hora_apertura, hora_cierre = _session_hours(df)

    es_apertura = df.index.hour == hora_apertura
    es_cierre = df.index.hour == hora_cierre

    # Precio de apertura de la sesión de contado, propagado hacia adelante
    # (solo usa información ya conocida, nunca futura) hasta la barra de
    # cierre del mismo día.
    apertura_sesion = df["open"].where(es_apertura).ffill()

    # Retorno acumulado de la sesión (en unidades de precio), ya materializado
    # hasta el cierre de cada barra.
    retorno_sesion = df["close"] - apertura_sesion

    # ATR clásico (Wilder simplificado con media móvil simple).
    prev_close = df["close"].shift(1)
    rango1 = df["high"] - df["low"]
    rango2 = (df["high"] - prev_close).abs()
    rango3 = (df["low"] - prev_close).abs()
    true_range = pd.concat([rango1, rango2, rango3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_n).mean()

    dia_semana = pd.Series(df.index.dayofweek, index=df.index)

    umbral_precio = umbral_ret * atr

    out = pd.DataFrame(index=df.index)
    out["dia_semana"] = dia_semana
    out["es_apertura_sesion"] = es_apertura
    out["es_cierre_sesion"] = es_cierre
    out["apertura_sesion"] = apertura_sesion
    out["retorno_sesion"] = retorno_sesion
    out["atr"] = atr
    out["umbral_precio"] = umbral_precio
    return out


def generate_signals(df, dia_ini, dia_fin, umbral_ret, atr_n, hold_bars):
    ind = indicators(df, dia_ini, dia_fin, umbral_ret, atr_n, hold_bars)

    lo = min(dia_ini, dia_fin)
    hi = max(dia_ini, dia_fin)

    en_dias_objetivo = (ind["dia_semana"] >= lo) & (ind["dia_semana"] <= hi)

    condicion_retorno = ind["retorno_sesion"] > ind["umbral_precio"]

    entries = (
        ind["es_cierre_sesion"]
        & en_dias_objetivo
        & condicion_retorno
        & ind["atr"].notna()
        & ind["apertura_sesion"].notna()
    ).fillna(False)

    # Salida por tiempo: hold_bars barras después de la entrada. shift(n) con
    # n positivo solo trae información pasada hacia el presente, nunca futura.
    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits