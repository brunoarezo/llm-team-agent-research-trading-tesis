import pandas as pd
import numpy as np
import math


# ---------------------------------------------------------------------------
# PRIMA OVERNIGHT DE CIERRE EUROPEO EN GDAXI (1h)
# con filtro de retroceso intradía y tendencia larga
#
# La hora de entrada/salida NO es un parámetro: se deriva una única vez de la
# propia estructura del índice de tiempos (qué hora es la última barra de
# cada día de calendario, cuál es la primera). Esto usa exclusivamente el
# timestamp de las barras -nunca precio ni volumen-, por lo que equivale a
# fijar de antemano el horario de la sesión de contado europea (un hecho de
# calendario conocido, no información futura de precio). Así se evita el
# fallo previo de dejar la hora como grado de libertad ("session_start_hour").
# ---------------------------------------------------------------------------


PARAM_SPACE = {
    "trend_ma": (50, 250, "int"),      # media móvil larga que define la tendencia
    "atr_n": (5, 30, "int"),           # ventana del ATR para normalizar el retroceso
    "pullback_thr": (-2.0, 1.0, "float"),  # umbral del retroceso intradía, en unidades de ATR
}


def _session_masks(df):
    """Máscaras fijas de cierre/apertura de sesión, derivadas solo del índice
    temporal (nunca de precio), sin ningún parámetro libre.

    - is_session_close: la barra cae en la hora que, de forma más frecuente
      en todo el histórico, es la última barra de cada día de calendario.
      Es una constante fija (un hecho de horario de mercado), por lo que
      comparar hour == constante es puramente causal: no requiere saber si
      habrá más barras después.
    - is_session_open: la barra es la primera vista para su día de
      calendario, detectado comparando con la fecha de la barra ANTERIOR
      (shift(1), es decir, solo mirando hacia atrás). Esto cae de forma
      natural en la primera barra disponible tras un festivo/día corto.
    """
    dates = pd.Series(df.index.normalize(), index=df.index)
    hours = pd.Series(df.index.hour, index=df.index)

    last_hour_per_day = hours.groupby(dates).max()
    session_close_hour = int(last_hour_per_day.mode().iloc[0])

    is_session_close = hours == session_close_hour

    prev_dates = dates.shift(1)
    is_session_open = dates.ne(prev_dates)
    is_session_open.iloc[0] = True

    return is_session_close, is_session_open, dates


def indicators(df, trend_ma, atr_n, pullback_thr):
    is_session_close, is_session_open, dates = _session_masks(df)

    # --- tendencia larga (causal: SMA con las trend_ma barras hasta la actual)
    trend_sma = df["close"].rolling(trend_ma, min_periods=trend_ma).mean()

    # --- ATR causal (usa el cierre anterior para el true range, sin centrar)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # el ATR usado en la condición de entrada excluye la propia barra de
    # entrada (se desplaza una barra) para que ningún dato de esa barra
    # participe en la condición
    atr_prev = atr.shift(1)

    # --- retroceso de la sesión diurna en curso, medido SIN la barra de
    # entrada: desde la apertura de la primera barra de contado del día
    # hasta el cierre de la barra inmediatamente anterior a la de entrada.
    day_first_open = df.groupby(dates)["open"].transform("first")
    prev_close_for_session = df["close"].shift(1)
    session_move = prev_close_for_session - day_first_open
    session_return = session_move / day_first_open
    pullback_atr = session_move / atr_prev

    out = pd.DataFrame(index=df.index)
    out["trend_sma"] = trend_sma
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["day_first_open"] = day_first_open
    out["session_return"] = session_return
    out["pullback_atr"] = pullback_atr
    out["is_session_close"] = is_session_close.astype(int)
    out["is_session_open"] = is_session_open.astype(int)
    return out


def generate_signals(df, trend_ma, atr_n, pullback_thr):
    ind = indicators(df, trend_ma, atr_n, pullback_thr)

    is_session_close = ind["is_session_close"].astype(bool)
    is_session_open = ind["is_session_open"].astype(bool)

    trend_filter = df["close"] > ind["trend_sma"]
    pullback_filter = ind["pullback_atr"] <= pullback_thr

    entries = is_session_close & trend_filter & pullback_filter
    exits = is_session_open

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits