import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, sma_n, hold_bars):
    close = df["close"]

    # SMA calculada solo sobre barras ya cerradas: se desplaza un periodo
    # para que en la barra i solo participen cierres hasta la barra i-1.
    sma_closed = close.rolling(window=sma_n, min_periods=sma_n).mean().shift(1)

    # Cierre de la barra previa cerrada (el que se usa para el filtro).
    close_prev_closed = close.shift(1)

    # Distancia continua del cierre previo a su SMA (para poder auditar
    # que no hay uso de información futura: solo depende de datos <= i-1).
    filter_distance = close_prev_closed - sma_closed

    # Día de la semana de la barra actual (0=lunes ... 6=domingo).
    day_of_week = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    # Marca si la barra actual es la primera barra de 4h de su día natural.
    bar_date = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = (bar_date != bar_date.shift(1)).astype(float)

    out = pd.DataFrame(
        {
            "sma_closed": sma_closed,
            "close_prev_closed": close_prev_closed,
            "filter_distance": filter_distance,
            "day_of_week": day_of_week,
            "is_first_bar_of_day": is_first_bar_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, hold_bars):
    ind = indicators(df, sma_n, hold_bars)

    eligible_day = ind["day_of_week"].isin([1.0, 2.0, 3.0])  # martes, miércoles, jueves
    filter_ok = ind["filter_distance"] > 0.0
    is_first_bar = ind["is_first_bar_of_day"] > 0.5

    entries = (eligible_day & filter_ok & is_first_bar).fillna(False)

    # Salida puramente temporal: hold_bars barras de 4h después de la entrada.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits