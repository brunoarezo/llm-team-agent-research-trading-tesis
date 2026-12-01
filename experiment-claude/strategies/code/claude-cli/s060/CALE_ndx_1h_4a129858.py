import pandas as pd
import numpy as np
import math

# Hora de cierre fija (formato 24h, hora del índice), NO optimizada: última
# barra horaria de la sesión regular. Es una constante estructural del
# calendario de mercado, no se deriva de los precios ni de todo el dataframe,
# así que no introduce información futura.
CLOSE_HOUR = 15

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "hold_bars": (1, 24, "int"),
    "prev_sessions": (1, 5, "int"),
    "ret_threshold": (-0.05, 0.02, "float"),
}


def indicators(df, n_fast, hold_bars, prev_sessions, ret_threshold):
    close = df["close"]
    high = df["high"]

    # Media móvil rápida: solo usa barras hasta la actual (rolling causal).
    sma_fast = close.rolling(window=n_fast, min_periods=n_fast).mean()

    # Cierre diario construido únicamente con las barras observadas dentro de
    # cada día natural (agregado intradía, no mira días futuros).
    day = df.index.normalize()
    daily_close = close.groupby(day).last()

    # Retorno acumulado de las `prev_sessions` sesiones previas YA CERRADAS:
    # retorno desde el cierre de (D - prev_sessions) hasta el cierre de (D-1).
    # Ambos extremos pertenecen a días estrictamente anteriores al día D de la
    # barra actual (shift con periodos positivos = solo pasado), por lo que
    # nunca se usa el cierre del propio día en curso ni de días futuros.
    prev_close = daily_close.shift(1)
    base_close = daily_close.shift(prev_sessions)
    prev_days_return_daily = prev_close / base_close - 1.0

    day_series = pd.Series(day, index=df.index)
    prev_days_return = day_series.map(prev_days_return_daily)

    # Máximo de las n_fast barras ANTERIORES a la actual: rolling causal
    # (ventana terminada en t) desplazado una barra para excluir la barra
    # actual y evitar la autorreferencia (close nunca podría superar un
    # máximo que se incluye a sí mismo).
    rolling_max_prior = high.rolling(window=n_fast, min_periods=n_fast).max().shift(1)

    # Propiedades propias de la barra actual (día de la semana, hora): se
    # conocen en el instante t sin necesidad de mirar barras futuras.
    is_thursday = pd.Series(df.index.dayofweek == 3, index=df.index)
    is_close_hour = pd.Series(df.index.hour == CLOSE_HOUR, index=df.index)
    is_target_bar = (is_thursday & is_close_hour).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["prev_days_return"] = prev_days_return
    out["rolling_max_prior"] = rolling_max_prior
    out["is_target_bar"] = is_target_bar
    return out


def generate_signals(df, n_fast, hold_bars, prev_sessions, ret_threshold):
    ind = indicators(df, n_fast, hold_bars, prev_sessions, ret_threshold)
    close = df["close"]

    is_target_bar = ind["is_target_bar"] > 0.5
    below_sma = close < ind["sma_fast"]
    bearish_drag = ind["prev_days_return"] < ret_threshold

    entries = (is_target_bar & below_sma & bearish_drag).fillna(False)

    # Salida por tiempo: hold_bars barras después de cada entrada. Usar
    # shift positivo desplaza la señal hacia adelante en el tiempo (usa
    # información pasada de la propia entrada), nunca información futura.
    time_exit = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada por ruptura: el cierre actual supera el máximo de
    # las n_fast barras previas (ya excluidas de la barra actual).
    breakout_exit = close > ind["rolling_max_prior"]

    exits = (time_exit | breakout_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits