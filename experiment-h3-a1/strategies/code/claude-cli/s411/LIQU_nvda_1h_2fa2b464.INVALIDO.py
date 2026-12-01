import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "caida_pct": (0.004, 0.04, "float"),
    "hold_bars": (1, 2, "int"),
    "objetivo_pct": (0.003, 0.03, "float"),
}


def indicators(df, caida_pct, hold_bars, objetivo_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    day = pd.Series(df.index.normalize(), index=df.index)

    # Apertura del día (conocida desde la primera barra, se mantiene fija el resto del día)
    day_open = open_.groupby(day).transform("first")

    # Rango del día acumulado SOLO con barras ya cerradas hasta la actual (causal)
    cum_low = low.groupby(day).cummin()
    cum_high = high.groupby(day).cummax()
    range_dia = cum_high - cum_low
    nivel_tercio_inferior = cum_low + 0.33 * range_dia

    # Retorno acumulado desde la apertura del día hasta el CIERRE DE LA BARRA ANTERIOR
    close_prev = close.shift(1)
    ret_acumulado_prev = (close_prev - day_open) / day_open

    # Identificación de la última barra de la sesión: solo se basa en el reloj
    # (hora de cada marca temporal), nunca en precios futuros.
    hour_of_bar = pd.Series(df.index.hour, index=df.index)
    hora_max_dia = hour_of_bar.groupby(day).transform("max")
    es_ultima_barra = (hour_of_bar == hora_max_dia).astype(float)

    cierre_en_tercio_inferior = (close <= nivel_tercio_inferior).astype(float)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["cum_low_dia"] = cum_low
    out["cum_high_dia"] = cum_high
    out["nivel_tercio_inferior"] = nivel_tercio_inferior
    out["ret_acumulado_prev"] = ret_acumulado_prev
    out["es_ultima_barra"] = es_ultima_barra
    out["cierre_en_tercio_inferior"] = cierre_en_tercio_inferior
    out["umbral_caida"] = -caida_pct
    out["umbral_objetivo"] = objetivo_pct
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, caida_pct, hold_bars, objetivo_pct):
    close = df["close"]
    open_ = df["open"]

    day = pd.Series(df.index.normalize(), index=df.index)
    day_open = open_.groupby(day).transform("first")

    cum_low = df["low"].groupby(day).cummin()
    cum_high = df["high"].groupby(day).cummax()
    range_dia = cum_high - cum_low
    nivel_tercio_inferior = cum_low + 0.33 * range_dia

    close_prev = close.shift(1)
    ret_acumulado_prev = (close_prev - day_open) / day_open

    hour_of_bar = pd.Series(df.index.hour, index=df.index)
    hora_max_dia = hour_of_bar.groupby(day).transform("max")
    es_ultima_barra = (hour_of_bar == hora_max_dia)

    caida_amplia = ret_acumulado_prev < -caida_pct
    cierre_debil = close <= nivel_tercio_inferior

    entries = (es_ultima_barra & caida_amplia & cierre_debil).fillna(False)

    # Salida programada: hold_bars barras después de la entrada (apertura de
    # la sesión siguiente, 1 o 2 barras tras el cierre de entrada).
    salida_programada = entries.shift(hold_bars).fillna(False)

    # Salida anticipada: si el retorno desde el cierre de entrada supera el objetivo,
    # evaluado para cada rezago posible dentro de la ventana de hold_bars (solo
    # usa precios pasados respecto de la barra actual, sin adelantar información).
    salida_anticipada = pd.Series(False, index=df.index)
    for lag in range(1, hold_bars + 1):
        entro_hace_lag = entries.shift(lag).fillna(False)
        ret_desde_entrada = close / close.shift(lag) - 1.0
        salida_anticipada = salida_anticipada | (entro_hace_lag & (ret_desde_entrada > objetivo_pct))

    exits = (salida_programada | salida_anticipada).fillna(False)

    return entries, exits