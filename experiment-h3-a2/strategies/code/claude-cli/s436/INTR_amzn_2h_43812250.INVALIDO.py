import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_pct": (0.001, 0.015, "float"),
    "close_loc_min": (0.3, 0.8, "float"),
    "range_mult": (0.5, 2.0, "float"),
    "atr_days": (5, 50, "int"),
}


def _session_bar_index(df):
    # Posición de cada barra dentro de su día (0 = primera barra del día)
    day = df.index.normalize()
    bar_pos = pd.Series(df.index, index=df.index).groupby(day).cumcount()
    return day, bar_pos


def indicators(df, gap_pct, close_loc_min, range_mult, atr_days):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    day, bar_pos = _session_bar_index(df)

    is_first_bar = (bar_pos == 0)

    # close del último barra del día hábil anterior: para cada barra,
    # el close "previo al día" es el close de la barra anterior al cambio de día.
    # Usamos shift(1) sobre close y lo restringimos a donde cambia el día.
    day_change = day != day.shift(1)
    prev_day_last_close = close.shift(1).where(day_change)
    prev_day_last_close = prev_day_last_close.ffill()

    gap = (open_ - prev_day_last_close) / prev_day_last_close

    bar_range = (high - low)
    close_loc = (close - low) / bar_range.replace(0, np.nan)

    # Rango medio histórico de las primeras barras de los últimos atr_days días
    # (solo usando información pasada, sin mirar el día actual)
    first_bar_range = bar_range.where(is_first_bar)
    # Serie solo con valores en primeras barras, forward-filled para disponer
    # del último valor conocido, luego promediada sobre una ventana de atr_days
    # observaciones pasadas (shift(1) para excluir la barra actual).
    first_bar_range_only = first_bar_range.dropna()
    avg_first_bar_range_series = first_bar_range_only.rolling(
        window=atr_days, min_periods=1
    ).mean().shift(1)
    avg_first_bar_range = avg_first_bar_range_series.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["close_loc"] = close_loc
    out["bar_range"] = bar_range
    out["avg_first_bar_range"] = avg_first_bar_range
    out["is_first_bar"] = is_first_bar
    out["bar_pos"] = bar_pos
    out["day"] = day
    return out


def generate_signals(df, gap_pct, close_loc_min, range_mult, atr_days):
    ind = indicators(df, gap_pct, close_loc_min, range_mult, atr_days)

    day = ind["day"]
    bar_pos = ind["bar_pos"]
    is_first_bar = ind["is_first_bar"]

    gap_down = ind["gap"] <= -gap_pct
    close_loc_ok = ind["close_loc"] >= close_loc_min
    range_ok = ind["bar_range"] >= (range_mult * ind["avg_first_bar_range"])

    entry_on_first_bar = is_first_bar & gap_down & close_loc_ok & range_ok
    entry_on_first_bar = entry_on_first_bar.fillna(False)

    # Última barra de cada día: la posición máxima dentro del grupo del día,
    # calculada solo con información pasada+actual (no futura): usamos
    # el tamaño final del grupo del día, que para días ya completos (todos
    # excepto el último día del dataframe) coincide con contar barras.
    # Para no mirar al futuro, detectamos "última barra del día" comparando
    # con la barra siguiente: es la última si el día siguiente cambia o es
    # el final de la serie. Esto solo usa el índice (no valores futuros de
    # señal), lo cual es válido porque el calendario de sesión es conocido
    # de antemano (no es información del mercado).
    next_day = day.shift(-1)
    is_last_bar_known_calendar = (day != next_day)
    # En la última fila del df, shift(-1) da NaN -> day != NaN es True,
    # lo cual es correcto: la última fila del dataset es el final de sesión
    # disponible, así que forzamos salida ahí también.
    is_last_bar = is_last_bar_known_calendar.fillna(True)

    entries = entry_on_first_bar
    exits = is_last_bar.copy()

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits