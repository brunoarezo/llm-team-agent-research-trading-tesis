import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_debilidad": (-0.03, 0.03, "float"),
    "take_pct": (0.005, 0.05, "float"),
    "hora_cierre": (10, 22, "int"),
}


def _bloques_calendario(df, hora_cierre):
    """
    Calcula, de forma causal (sin mirar al futuro), el día calendario y el
    precio de apertura de cada día, junto con las marcas de "barra de cierre
    de sesión" para jueves y viernes.

    - El día calendario y el 'open' del día se detectan con shift(1) (hacia
      atrás) y ffill (propaga hacia adelante un valor ya observado): nunca
      usan información de barras futuras.
    - La "barra de cierre de sesión" se identifica por la hora de la propia
      barra (hora_cierre), un dato conocido de antemano por el calendario de
      mercado, no derivado de precios futuros.
    """
    idx = df.index

    dia = pd.Series(idx.normalize(), index=idx)
    es_primera_barra_dia = dia.ne(dia.shift(1))  # True en la 1a barra de cada día (usa solo el pasado)

    dia_open = df["open"].where(es_primera_barra_dia).ffill()  # solo propaga valores ya conocidos

    hora = pd.Series(idx.hour, index=idx)
    weekday = pd.Series(idx.weekday, index=idx)  # lunes=0 ... viernes=4

    es_cierre_sesion = hora.eq(hora_cierre)
    es_cierre_jueves = es_cierre_sesion & weekday.eq(3)
    es_cierre_viernes = es_cierre_sesion & weekday.eq(4)

    return dia_open, es_cierre_jueves, es_cierre_viernes


def indicators(df, umbral_debilidad, take_pct, hora_cierre):
    dia_open, es_cierre_jueves, es_cierre_viernes = _bloques_calendario(df, hora_cierre)

    retorno_jueves = df["close"] / dia_open - 1.0

    entrada_candidata = es_cierre_jueves & (retorno_jueves < umbral_debilidad)

    precio_entrada = df["close"].where(entrada_candidata).ffill()  # propaga el precio de la última entrada conocida
    retorno_acumulado = df["close"] / precio_entrada - 1.0

    out = pd.DataFrame(index=df.index)
    out["dia_open"] = dia_open
    out["retorno_jueves"] = retorno_jueves
    out["precio_entrada"] = precio_entrada
    out["retorno_acumulado"] = retorno_acumulado
    out["es_cierre_jueves"] = es_cierre_jueves.astype(int)
    out["es_cierre_viernes"] = es_cierre_viernes.astype(int)
    return out


def generate_signals(df, umbral_debilidad, take_pct, hora_cierre):
    dia_open, es_cierre_jueves, es_cierre_viernes = _bloques_calendario(df, hora_cierre)

    retorno_jueves = df["close"] / dia_open - 1.0

    # Entrada: última barra del jueves (hora de cierre), comprando debilidad.
    entries = (es_cierre_jueves & (retorno_jueves < umbral_debilidad)).fillna(False)

    # Precio de entrada propagado hacia adelante desde la última entrada conocida (solo pasado).
    precio_entrada = df["close"].where(entries).ffill()
    retorno_acumulado = df["close"] / precio_entrada - 1.0

    salida_take_profit = (retorno_acumulado > take_pct).fillna(False)

    # Salida: última barra del viernes de la misma semana, o antes por take profit.
    exits = (es_cierre_viernes | salida_take_profit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits