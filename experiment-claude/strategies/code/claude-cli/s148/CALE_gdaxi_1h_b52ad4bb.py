import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.05, 2.0, "float"),
    "gap_max": (1.0, 8.0, "float"),
    "confirm_frac": (0.0, 0.6, "float"),
    "stop_pct": (0.3, 5.0, "float"),
    "session_close_hour": (10, 23, "int"),
}


def indicators(df, gap_min, gap_max, confirm_frac, stop_pct, session_close_hour):
    idx = df.index
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    # Identificador de semana ISO, calculado solo con la propia marca temporal
    # de cada barra (sin mirar barras futuras).
    iso = idx.isocalendar()
    week_id = pd.Series(
        iso["year"].astype(int).values * 100 + iso["week"].astype(int).values,
        index=idx,
    )

    # "Primera barra de la semana": se compara con la barra ANTERIOR (shift(1),
    # pasado), nunca con la siguiente. Causal.
    prev_week_id = week_id.shift(1)
    is_first_bar_of_week = (week_id != prev_week_id)

    # Hueco de fin de semana: apertura de la primera barra vs. último cierre
    # disponible (la barra inmediatamente anterior en la serie, típicamente el
    # cierre del viernes). Solo usa datos pasados.
    prev_close = close.shift(1)
    gap_pct = (open_ - prev_close) / prev_close * 100.0

    # Posición del cierre dentro del rango de su propia barra (ya cerrada).
    range_hl = high - low
    confirm_ratio = pd.Series(
        np.where(range_hl > 0, (close - low) / range_hl, 0.5), index=idx
    )

    # Hora del día de cada barra: dato propio de la barra, no derivado del
    # futuro. La hora que marca el "cierre de sesión" es un PARÁMETRO fijo
    # (session_close_hour), no algo inferido mirando la barra siguiente.
    hour = pd.Series(idx.hour, index=idx)
    is_last_bar_of_day = (hour == session_close_hour)

    # Condición de entrada (evaluable solo con datos de la propia barra y
    # anteriores).
    entry_condition = (
        is_first_bar_of_week
        & (gap_pct <= -gap_min)
        & (gap_pct >= -gap_max)
        & (confirm_ratio > confirm_frac)
    ).fillna(False)

    # Precio de entrada propagado hacia adelante SOLO dentro del mismo día
    # calendario (ffill = usa el último valor pasado disponible, nunca uno
    # futuro), para poder calcular el retorno intradía desde la entrada.
    day_key = pd.Series(idx.normalize(), index=idx)
    entry_price_raw = pd.Series(np.where(entry_condition, close, np.nan), index=idx)
    entry_price_for_day = entry_price_raw.groupby(day_key).transform(lambda s: s.ffill())

    intraday_return_pct = (close / entry_price_for_day - 1.0) * 100.0

    out = pd.DataFrame(
        {
            "week_id": week_id.astype(float),
            "is_first_bar_of_week": is_first_bar_of_week.astype(float),
            "gap_pct": gap_pct,
            "confirm_ratio": confirm_ratio,
            "hour": hour.astype(float),
            "is_last_bar_of_day": is_last_bar_of_day.astype(float),
            "entry_condition": entry_condition.astype(float),
            "entry_price_for_day": entry_price_for_day,
            "intraday_return_pct": intraday_return_pct,
        },
        index=idx,
    )
    return out


def generate_signals(df, gap_min, gap_max, confirm_frac, stop_pct, session_close_hour):
    ind = indicators(df, gap_min, gap_max, confirm_frac, stop_pct, session_close_hour)

    entries = (ind["entry_condition"] > 0.5).fillna(False)

    is_last_bar_of_day = (ind["is_last_bar_of_day"] > 0.5).fillna(False)
    stop_triggered = (ind["intraday_return_pct"] < -stop_pct).fillna(False)

    exits = (is_last_bar_of_day | stop_triggered).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits