import pandas as pd
import numpy as np

PARAM_SPACE = {
    "session_open_hour": (6, 14, "int"),
    "session_close_hour": (16, 23, "int"),
    "trend_n": (10, 60, "int"),
    "hold_bars": (3, 14, "int"),
    "min_session_return": (0.0, 1.0, "float"),
}


def indicators(df, session_open_hour, session_close_hour, trend_n, hold_bars, min_session_return):
    hour = df.index.hour
    day_key = df.index.normalize()

    # Precio de cierre en la barra de apertura de sesión americana (session_open_hour),
    # propagado hacia adelante SOLO dentro del mismo día calendario (causal).
    open_hour_close = df["close"].where(hour == session_open_hour)
    session_open_close = open_hour_close.groupby(day_key).ffill()

    # Retorno de la sesión americana ya cerrada, calculado sobre barras cerradas.
    session_return = df["close"] / session_open_close - 1.0

    # Filtro de tendencia: media móvil trasera (no centrada) de trend_n barras.
    sma_trend = df["close"].rolling(window=trend_n, min_periods=trend_n).mean()
    close_vs_sma = df["close"] / sma_trend - 1.0

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["sma_trend"] = sma_trend
    out["close_vs_sma"] = close_vs_sma
    out["is_close_bar"] = (hour == session_close_hour).astype(float)
    return out


def generate_signals(df, session_open_hour, session_close_hour, trend_n, hold_bars, min_session_return):
    ind = indicators(df, session_open_hour, session_close_hour, trend_n, hold_bars, min_session_return)

    hour = df.index.hour
    is_close_bar = (hour == session_close_hour)

    threshold = min_session_return / 100.0
    entries = (
        is_close_bar
        & (ind["session_return"] > threshold)
        & (df["close"] > ind["sma_trend"])
    ).fillna(False)

    # Identificador de tramo: se incrementa exactamente en cada barra de entrada,
    # de modo que cada tramo empieza en su propia barra de entrada (causal).
    group_id = entries.cumsum()
    cumcount = df.groupby(group_id).cumcount()

    # Mínimo de la barra de entrada, fijado en el momento de la entrada y
    # propagado dentro de su tramo (no usa información futura).
    low_at_entry = df["low"].where(entries)
    low_at_entry = low_at_entry.groupby(group_id).transform("first")

    time_exit = (group_id > 0) & (cumcount == hold_bars)
    stop_exit = (
        (group_id > 0)
        & (cumcount >= 1)
        & (cumcount <= hold_bars)
        & (df["close"] < low_at_entry)
    )

    exits = (time_exit | stop_exit).fillna(False)
    exits = exits & ~entries

    return entries, exits