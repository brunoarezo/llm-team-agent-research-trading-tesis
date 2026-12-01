import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (2, 12, "int"),
    "hold_bars": (2, 30, "int"),
    "penetration_frac": (0.0, 0.5, "float"),
    "confirm_frac": (0.0, 0.5, "float"),
}

# Última barra de 15min de la sesión de contado del Nasdaq (9:30-16:00 ET).
# Es un dato de calendario fijo y conocido de antemano (no depende de precios
# futuros): se determina únicamente por la marca de tiempo de la propia barra.
_LAST_BAR_TIME = pd.Timestamp("15:45").time()


def _opening_range(df, or_bars):
    """Calcula el máximo/mínimo del rango de apertura (primeras or_bars barras
    de cada sesión) y la posición de cada barra dentro de su sesión.

    El valor del rango se transmite a todas las barras del día (necesario
    para poder enmascararlo), pero solo se usa —tanto aquí como en
    generate_signals— a partir de la barra en la que el rango ya está
    cerrado (bar_num >= or_bars), de modo que nunca se emplea información
    de barras que todavía no han ocurrido respecto a la barra evaluada.
    """
    day = df.index.normalize()
    bar_num = df.groupby(day).cumcount()

    or_high = df.groupby(day)["high"].transform(lambda s: s.iloc[:or_bars].max())
    or_low = df.groupby(day)["low"].transform(lambda s: s.iloc[:or_bars].min())

    range_ready = bar_num >= or_bars
    return or_high, or_low, bar_num, range_ready


def indicators(df, or_bars, hold_bars, penetration_frac, confirm_frac):
    or_high, or_low, bar_num, range_ready = _opening_range(df, or_bars)
    or_range = or_high - or_low

    penetration_level = or_low - penetration_frac * or_range
    confirm_level = or_low + confirm_frac * or_range

    out = pd.DataFrame(index=df.index)
    out["or_high"] = or_high.where(range_ready)
    out["or_low"] = or_low.where(range_ready)
    out["or_range"] = or_range.where(range_ready)
    out["bar_num"] = bar_num
    out["penetration_level"] = penetration_level.where(range_ready)
    out["confirm_level"] = confirm_level.where(range_ready)

    # hold_bars no genera un valor continuo propio (es un conteo de barras
    # aplicado en generate_signals), pero se deja constante como referencia
    # de qué parámetro rige la salida por tiempo.
    out["hold_bars_param"] = hold_bars
    return out


def generate_signals(df, or_bars, hold_bars, penetration_frac, confirm_frac):
    ind = indicators(df, or_bars, hold_bars, penetration_frac, confirm_frac)

    range_ready = ind["bar_num"] >= or_bars
    or_high = ind["or_high"]
    or_low = ind["or_low"]
    penetration_level = ind["penetration_level"]
    confirm_level = ind["confirm_level"]

    # Entrada: la barra perfora el mínimo del rango de apertura ya cerrado
    # (con un margen mínimo de penetración) y su propio cierre vuelve a
    # situarse por encima de dicho mínimo (con un margen mínimo de
    # reconquista). Todo se evalúa con datos de la barra actual y del
    # rango ya cerrado en barras previas: no hay uso de información futura.
    entries = (
        range_ready
        & (df["low"] < penetration_level)
        & (df["close"] > or_low)
        & (df["close"] > confirm_level)
    ).fillna(False)

    # Salida 1: se alcanza el máximo del rango de apertura.
    target_hit = ((df["high"] >= or_high) & range_ready).fillna(False)

    # Salida 2: transcurridas hold_bars barras desde la entrada. Se usa un
    # desplazamiento hacia adelante (shift positivo) de la propia señal de
    # entrada, es decir, información estrictamente pasada respecto a la
    # barra de salida evaluada.
    time_exit = entries.shift(hold_bars, fill_value=False)

    # Salida 3: cierre de la sesión de contado, determinado únicamente por
    # la hora de la propia barra (horario de mercado fijo y conocido de
    # antemano), sin mirar barras futuras del día.
    bar_time = df.index.time
    session_close_exit = pd.Series(bar_time >= _LAST_BAR_TIME, index=df.index)

    exits = (target_hit | time_exit | session_close_exit).fillna(False)

    return entries, exits