import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "entry_hour_idx": (0, 11, "int"),
    "weak_thr": (0.0005, 0.02, "float"),
    "hold_bars": (2, 24, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def _selected_hour(df, entry_hour_idx):
    # Los timestamps de 2h no siempre empiezan en hora par (depende del feed),
    # así que en vez de comparar contra una hora de reloj arbitraria (que
    # podría no existir nunca en la rejilla y anular la señal), se elige entre
    # las horas de barra que SÍ existen en los datos, indexando de forma
    # cíclica. Esto es una propiedad estructural de la rejilla temporal, no
    # una estadística de precio, así que no introduce información futura.
    unique_hours = sorted(pd.unique(df.index.hour))
    if len(unique_hours) == 0:
        return 0
    return unique_hours[int(entry_hour_idx) % len(unique_hours)]


def indicators(df, entry_dow, entry_hour_idx, weak_thr, hold_bars):
    close = df["close"]

    week_id = _week_id(df.index)
    # Último cierre de cada semana calendario (viernes, última barra de 2h
    # antes del fin de semana), usando solo barras ya cerradas.
    last_close_per_week = close.groupby(week_id).last()
    # Se referencia siempre a la semana ANTERIOR (shift(1) sobre la serie de
    # semanas ya ordenada cronológicamente): para cualquier barra de la
    # semana W, el cierre de referencia es el de la semana W-1, que ya es
    # historia cuando se evalúa la barra actual -> sin look-ahead.
    prev_week_close = last_close_per_week.shift(1)
    ref_close = week_id.map(prev_week_close)
    ref_close = pd.Series(ref_close.values, index=df.index)

    cum_return = close / ref_close - 1.0

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    entry_dow_int = int(round(entry_dow))
    entry_dow_int = min(max(entry_dow_int, 0), 4)
    sel_hour = _selected_hour(df, entry_hour_idx)

    out = pd.DataFrame(index=df.index)
    out["ref_close"] = ref_close
    out["cum_return_since_prev_friday"] = cum_return
    out["dayofweek"] = dow
    out["hour"] = hour
    out["target_dow"] = entry_dow_int
    out["target_hour"] = sel_hour
    out["weak_threshold"] = -float(weak_thr)
    return out


def generate_signals(df, entry_dow, entry_hour_idx, weak_thr, hold_bars):
    ind = indicators(df, entry_dow, entry_hour_idx, weak_thr, hold_bars)

    time_match = (ind["dayofweek"] == ind["target_dow"]) & (
        ind["hour"] == ind["target_hour"]
    )
    weakness = ind["cum_return_since_prev_friday"] < -float(weak_thr)

    entries = (time_match & weakness).fillna(False)
    entries = entries.astype(bool)

    hold = int(hold_bars)
    if hold < 1:
        hold = 1
    # Salida por tiempo fijo: hold_bars barras después de cada entrada.
    # shift(+hold) empuja la señal hacia adelante en el tiempo (causal),
    # nunca hacia atrás -> no usa información futura.
    exits = entries.shift(hold, fill_value=False)
    exits = exits.astype(bool)

    return entries, exits