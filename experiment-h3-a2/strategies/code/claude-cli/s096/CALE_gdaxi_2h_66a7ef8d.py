import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_inicio": (0, 3, "int"),     # día de la semana inicial del rango de entrada (0=lunes ... 4=viernes)
    "dia_fin": (1, 4, "int"),        # día de la semana final del rango de entrada
    "ret_umbral": (-0.01, 0.03, "float"),  # umbral máximo del retorno del día anterior completo
    "hold_bars": (1, 10, "int"),     # nº de barras de 2h que se mantiene la posición
}


def _prev_day_return(df):
    """Retorno close-to-close del día de negociación ANTERIOR ya cerrado,
    difundido a cada barra intradía del día actual. No usa datos futuros:
    para las barras del día D solo se emplea el cierre del día D-1 (o antes),
    obtenido a partir de barras ya cerradas."""
    date_key = df.index.normalize()
    date_series = pd.Series(date_key, index=df.index)

    daily_close = df.groupby(date_key)["close"].last().sort_index()
    daily_ret = daily_close.pct_change()
    prev_day_ret = daily_ret.shift(1)  # en la fecha D, valor = retorno del día D-1

    mapped = date_series.map(prev_day_ret)
    mapped.index = df.index
    return mapped.astype(float)


def _first_bar_of_day(df):
    date_key = df.index.normalize()
    date_series = pd.Series(date_key, index=df.index)
    prev_date = date_series.shift(1)
    is_first = (date_series != prev_date)
    is_first.iloc[0] = True
    return is_first


def indicators(df, dia_inicio, dia_fin, ret_umbral, hold_bars):
    dayofweek = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    lo = float(min(dia_inicio, dia_fin))
    hi = float(max(dia_inicio, dia_fin))
    day_in_range = ((dayofweek >= lo) & (dayofweek <= hi)).astype(float)

    prev_day_ret = _prev_day_return(df)
    is_first_bar_of_day = _first_bar_of_day(df).astype(float)

    out = pd.DataFrame(
        {
            "dayofweek": dayofweek,
            "day_in_range": day_in_range,
            "prev_day_return": prev_day_ret,
            "is_first_bar_of_day": is_first_bar_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_inicio, dia_fin, ret_umbral, hold_bars):
    ind = indicators(df, dia_inicio, dia_fin, ret_umbral, hold_bars)

    entries = (
        (ind["is_first_bar_of_day"] > 0.5)
        & (ind["day_in_range"] > 0.5)
        & (ind["prev_day_return"] <= ret_umbral)
    )
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    positions = np.arange(n)
    date_key = df.index.normalize()

    # Posición (entera) de la última barra de cada día de negociación.
    last_pos_of_day = (
        pd.Series(positions, index=df.index)
        .groupby(date_key)
        .transform("last")
        .to_numpy()
    )

    hold = int(hold_bars)
    exit_positions = np.minimum(positions + hold, last_pos_of_day)
    exit_positions = exit_positions[entries.to_numpy()]

    exits = pd.Series(False, index=df.index)
    if len(exit_positions) > 0:
        exits.iloc[np.unique(exit_positions)] = True

    return entries, exits