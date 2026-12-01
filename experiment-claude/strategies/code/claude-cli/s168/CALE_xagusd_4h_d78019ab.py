import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),      # 0=lunes ... 4=viernes. Ancla de calendario (miércoles=2)
    "lookback": (3, 15, "int"),       # nº de barras 4h cerradas previas para medir el retorno de liquidación
    "ma_n": (10, 50, "int"),          # periodo de la media móvil de referencia
    "hold_bars": (3, 20, "int"),      # barras 4h que se mantiene la posición tras la entrada
}


def _last_bar_of_target_day(df, dia_semana):
    """
    Marca, para cada barra, si es la ÚLTIMA barra de 4h de la jornada
    correspondiente a `dia_semana`. No usa información futura: se apoya
    únicamente en la grilla horaria fija de muestreo (las horas en las que
    se publican barras de 4h son conocidas de antemano, igual que en
    trading real se sabe a qué hora cierra la jornada), no en estadísticos
    de precio ni en barras posteriores.
    """
    idx = df.index
    hour_max = idx.hour.max()  # hora de cierre de jornada según la grilla fija de muestreo
    is_last_bar_of_day = idx.hour == hour_max
    is_target_day = idx.dayofweek == dia_semana
    return is_target_day & is_last_bar_of_day


def indicators(df, dia_semana, lookback, ma_n, hold_bars):
    close = df["close"]

    # Media móvil de referencia (usa solo barras cerradas hasta la actual)
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # Retorno de las `lookback` barras cerradas ANTERIORES a la barra actual
    # (excluye la barra actual: shift(1) desplaza el retorno un paso hacia
    # atrás, por lo que solo usa información ya cerrada y pasada).
    ret_prev = close.pct_change(lookback).shift(1)

    # Marca de calendario: última barra de 4h del día objetivo
    target_last_bar = _last_bar_of_target_day(df, dia_semana).astype(int)

    out = pd.DataFrame(
        {
            "ma": ma,
            "ret_prev_lookback": ret_prev,
            "close_vs_ma": close - ma,
            "target_last_bar": target_last_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_semana, lookback, ma_n, hold_bars):
    close = df["close"]
    ind = indicators(df, dia_semana, lookback, ma_n, hold_bars)

    ma = ind["ma"]
    ret_prev = ind["ret_prev_lookback"]
    target_last_bar = ind["target_last_bar"].astype(bool)

    # Debilidad efectiva ya materializada: retorno previo negativo y close
    # actual por debajo de la media móvil, ambos evaluados con datos ya
    # cerrados hasta la barra actual.
    weak_prior_return = ret_prev < 0
    below_ma = close < ma

    entries = target_last_bar & weak_prior_return & below_ma
    entries = entries.fillna(False)

    # Salida temporal: exactamente `hold_bars` barras después de cada entrada
    # (shift positivo => solo usa información pasada respecto a la barra actual).
    timed_exit = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida anticipada: el close recupera la media móvil.
    ma_recovery_exit = (close > ma).fillna(False)

    exits = (timed_exit | ma_recovery_exit).fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits