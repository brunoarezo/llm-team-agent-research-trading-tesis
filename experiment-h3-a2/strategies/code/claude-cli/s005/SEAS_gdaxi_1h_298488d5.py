import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Persistencia del hueco de apertura europea en el DAX
# ---------------------------------------------------------------------------
# Idea: la primera barra horaria de la sesión europea concentra flujo de
# ejecución institucional forzado (rebalanceos, órdenes acumuladas de la
# noche). Si esa barra abre con hueco alcista respecto al cierre de la
# sesión anterior y cierra por encima de su propia apertura (confirmación
# de que el flujo empuja el precio), y el mercado está en tendencia
# (close > SMA), se compra al cierre de esa barra. Se sale al cierre de la
# barra programada de fin de ventana (por defecto ~16:00) o antes si el
# precio cae por debajo del mínimo de la barra de entrada.
#
# NOTA sobre el fallo anterior: la señal exigía que la barra de entrada
# coincidiera exactamente con la hora "08" del índice. Si el dataset
# etiqueta las barras horarias con una convención distinta (p. ej. hora de
# cierre de vela en vez de apertura, o timezone distinto a CET), esa
# condición nunca se cumplía y la estrategia jamás disparaba. Se corrige
# identificando la "primera barra de la sesión europea" de forma robusta,
# como la primera barra observada de cada día calendario en los propios
# datos, en lugar de fijar una hora exacta que puede no coincidir con la
# convención de timestamp del dataset. Esto no introduce look-ahead: solo
# compara la fecha de la barra actual con la de la barra inmediatamente
# anterior, ambas ya conocidas en el momento de evaluar la barra actual.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "gap_min_pct": (0.02, 0.4, "float"),     # hueco alcista mínimo (%) vs cierre de la sesión previa
    "sma_period": (20, 80, "int"),           # periodo de la media móvil de tendencia (barras horarias)
    "exit_hour": (13, 18, "int"),            # hora (índice.hour) a partir de la cual se cierra la posición
    "stop_buffer_pct": (0.0, 0.6, "float"),  # margen (%) bajo el mínimo de la barra de entrada para el stop
}


def _first_bar_of_day(df):
    """Marca True en la primera barra observada de cada día calendario.
    Solo compara la fecha de la barra actual con la de la barra anterior:
    no usa ninguna información posterior a la barra evaluada."""
    day = df.index.normalize()
    is_first = np.zeros(len(df), dtype=bool)
    if len(df) > 0:
        is_first[0] = True
        if len(df) > 1:
            is_first[1:] = day.values[1:] != day.values[:-1]
    return pd.Series(is_first, index=df.index), day


def _prev_session_close(df, day):
    """Cierre de la última barra de la sesión (día) inmediatamente anterior.
    Se calcula agregando por día ya cerrado y desplazando una posición: para
    cualquier barra del día D solo se usa el cierre consolidado del día
    D-1, que ya terminó por completo antes de que empiece el día D."""
    daily_last_close = df.groupby(day)["close"].last()
    prev_close_by_day = daily_last_close.shift(1)
    mapped = day.map(prev_close_by_day)
    return pd.Series(mapped, index=df.index, dtype=float)


def indicators(df, gap_min_pct, sma_period, exit_hour, stop_buffer_pct):
    close = df["close"]
    open_ = df["open"]

    is_entry_window, day = _first_bar_of_day(df)
    prev_session_close = _prev_session_close(df, day)

    gap_pct = (open_ - prev_session_close) / prev_session_close * 100.0

    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()

    bullish_bar = close > open_
    close_above_sma = close > sma

    entry_signal = (
        is_entry_window
        & (gap_pct > gap_min_pct)
        & bullish_bar
        & close_above_sma
    ).fillna(False)

    hour_of_bar = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "prev_session_close": prev_session_close,
            "gap_pct": gap_pct,
            "sma": sma,
            "is_entry_window": is_entry_window.astype(float),
            "bullish_bar": bullish_bar.astype(float),
            "close_above_sma": close_above_sma.astype(float),
            "hour_of_bar": hour_of_bar.astype(float),
            "exit_hour_param": float(exit_hour),
            "stop_buffer_pct_param": float(stop_buffer_pct),
            "entry_signal": entry_signal.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_min_pct, sma_period, exit_hour, stop_buffer_pct):
    ind = indicators(df, gap_min_pct, sma_period, exit_hour, stop_buffer_pct)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_signal = ind["entry_signal"].astype(bool)
    close = df["close"]
    low = df["low"]
    hour = df.index.hour
    day = df.index.normalize()

    in_position = False
    entry_low = np.nan
    entry_day = None

    n = len(df)
    for i in range(n):
        if in_position:
            day_changed = day[i] != entry_day
            time_exit = hour[i] >= exit_hour
            stop_level = entry_low * (1.0 - stop_buffer_pct / 100.0)
            stop_exit = close.iloc[i] < stop_level

            if day_changed or time_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                entry_low = np.nan
                entry_day = None
            continue

        if entry_signal.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_low = low.iloc[i]
            entry_day = day[i]

    return entries, exits