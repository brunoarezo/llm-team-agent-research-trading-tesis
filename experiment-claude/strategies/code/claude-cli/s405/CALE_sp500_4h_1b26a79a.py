import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_entrada": (0, 2, "int"),   # 0=lunes, 1=lunes-martes, 2=martes-miercoles
    "ventana_ma": (5, 60, "int"),
    "hold_bars": (1, 15, "int"),
}


def _dias_grupo(dias_entrada):
    if dias_entrada <= 0:
        return {0}
    elif dias_entrada == 1:
        return {0, 1}
    else:
        return {1, 2}


def _weekly_prev_series(df, ventana_ma):
    """Construye, por barra, el cierre semanal de la semana ANTERIOR ya
    materializada, su media móvil de 'ventana_ma' semanas y la condición
    (cierre_semana_anterior < media). Todo se calcula a nivel semanal y
    luego se desplaza una semana antes de mapearlo a las barras, de modo
    que ninguna barra usa información de su propia semana ni de semanas
    futuras."""
    week_id = df.index.to_period("W")

    weekly_close = df["close"].groupby(week_id).last()
    weekly_close = weekly_close.sort_index()

    weekly_ma = weekly_close.rolling(ventana_ma, min_periods=ventana_ma).mean()
    weekly_cond = (weekly_close < weekly_ma).astype(float)

    # Desplazamos una semana: los valores que se usan en la semana N
    # provienen exclusivamente de la semana N-1, ya cerrada.
    prev_close = weekly_close.shift(1)
    prev_ma = weekly_ma.shift(1)
    prev_cond = weekly_cond.shift(1)

    week_id_series = pd.Series(week_id, index=df.index)

    bar_prev_close = week_id_series.map(prev_close)
    bar_prev_ma = week_id_series.map(prev_ma)
    bar_prev_cond = week_id_series.map(prev_cond)

    return bar_prev_close, bar_prev_ma, bar_prev_cond


def _is_first_bar_of_day(df):
    dates = df.index.date
    is_first = np.zeros(len(df), dtype=bool)
    if len(df) > 0:
        is_first[0] = True
        if len(df) > 1:
            is_first[1:] = dates[1:] != dates[:-1]
    return pd.Series(is_first, index=df.index)


def indicators(df, dias_entrada, ventana_ma, hold_bars):
    bar_prev_close, bar_prev_ma, bar_prev_cond = _weekly_prev_series(df, ventana_ma)
    day_of_week = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    is_first_bar_of_day = _is_first_bar_of_day(df).astype(float)

    out = pd.DataFrame(index=df.index)
    out["weekly_close_prev"] = bar_prev_close
    out["weekly_ma_prev"] = bar_prev_ma
    out["condition_prev_below_ma"] = bar_prev_cond
    out["day_of_week"] = day_of_week
    out["is_first_bar_of_day"] = is_first_bar_of_day
    return out


def generate_signals(df, dias_entrada, ventana_ma, hold_bars):
    ind = indicators(df, dias_entrada, ventana_ma, hold_bars)

    dias_validos = _dias_grupo(dias_entrada)

    day_match = ind["day_of_week"].isin(dias_validos)
    first_bar = ind["is_first_bar_of_day"].fillna(0).astype(bool)
    condicion = ind["condition_prev_below_ma"].fillna(0).astype(bool)

    entries = (day_match & first_bar & condicion).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    return entries, exits