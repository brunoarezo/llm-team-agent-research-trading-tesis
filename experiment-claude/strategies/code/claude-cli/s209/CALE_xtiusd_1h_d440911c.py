import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "target_dow": (0, 6, "int"),        # dia de la semana del informe (0=lunes ... 2=miercoles)
    "event_hour": (0, 23, "int"),       # hora del dia (segun el indice) en que sale el informe
    "pre_event_bars": (1, 8, "int"),    # barras previas al informe consideradas para la entrada
    "range_mult": (0.5, 2.5, "float"),  # multiplicador de ATR para el filtro de rango contenido
    "hold_bars": (1, 8, "int"),         # barras tras el evento para el cierre por tiempo
}

_ATR_N = 14  # ventana fija del ATR usado en el filtro de rango contenido


def _hours_to_and_since_event(index, target_dow, event_hour):
    dow = index.dayofweek.to_numpy()
    hour = index.hour.to_numpy()

    week_hour_current = dow * 24 + hour
    week_hour_event = target_dow * 24 + event_hour

    diff_to = week_hour_event - week_hour_current
    diff_to = np.where(diff_to < 0, diff_to + 7 * 24, diff_to)

    diff_since = week_hour_current - week_hour_event
    diff_since = np.where(diff_since < 0, diff_since + 7 * 24, diff_since)

    return diff_to, diff_since


def indicators(df, target_dow, event_hour, pre_event_bars, range_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(_ATR_N, min_periods=_ATR_N).mean()
    avg_tr3 = true_range.rolling(3, min_periods=3).mean()

    hours_to_event, hours_since_event = _hours_to_and_since_event(
        df.index, target_dow, event_hour
    )
    hours_to_event = pd.Series(hours_to_event, index=df.index)
    hours_since_event = pd.Series(hours_since_event, index=df.index)

    close_ref = close.shift(pre_event_bars)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["avg_tr3"] = avg_tr3
    out["range_ratio"] = avg_tr3 / atr
    out["hours_to_event"] = hours_to_event
    out["hours_since_event"] = hours_since_event
    out["close_ref"] = close_ref
    out["close_vs_ref"] = close - close_ref

    return out


def generate_signals(df, target_dow, event_hour, pre_event_bars, range_mult, hold_bars):
    ind = indicators(df, target_dow, event_hour, pre_event_bars, range_mult, hold_bars)
    close = df["close"]
    low = df["low"]

    in_pre_window = (ind["hours_to_event"] >= 1) & (ind["hours_to_event"] <= pre_event_bars)
    contained_range = ind["avg_tr3"] < (range_mult * ind["atr"])
    fell_from_ref = close < ind["close_ref"]

    entries = in_pre_window & contained_range & fell_from_ref
    entries = entries.fillna(False)

    entry_low = low.where(entries).ffill()

    calendar_exit = ind["hours_since_event"] == hold_bars
    stop_exit = close < entry_low

    exits = calendar_exit | stop_exit
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits