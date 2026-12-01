import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "k1": (0.3, 3.0, "float"),
    "k2": (0.2, 2.5, "float"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=atr_period, min_periods=atr_period).mean()


def indicators(df, atr_period, k1, k2):
    atr = _atr(df, atr_period)

    date_key = pd.Series(df.index.normalize(), index=df.index)
    day_open = df["open"].groupby(date_key).transform("first")

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    friday_drop = day_open - df["close"]
    prev_close = df["close"].shift(1)
    monday_gap = df["open"] - prev_close

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["day_open"] = day_open
    out["dow"] = dow
    out["hour"] = hour
    out["friday_drop"] = friday_drop
    out["friday_drop_threshold"] = k1 * atr
    out["monday_gap"] = monday_gap
    out["monday_gap_threshold"] = -(k2 * atr)
    return out


def generate_signals(df, atr_period, k1, k2):
    atr = _atr(df, atr_period)

    date_key = pd.Series(df.index.normalize(), index=df.index)
    day_open = df["open"].groupby(date_key).transform("first")
    is_first_bar_of_day = date_key.ne(date_key.shift(1))

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # --- Entradas: viernes, barra de 2h que cierra a las 20:00 CET ---
    friday_mask = dow == 4
    entry_hour_mask = hour == 20
    friday_drop = day_open - df["close"]

    entries = (
        friday_mask
        & entry_hour_mask
        & (df["close"] < day_open)
        & (friday_drop > (k1 * atr))
    )
    entries = entries.fillna(False).astype(bool)

    # --- Salidas: primera barra completa del lunes ---
    monday_mask = dow == 0
    first_monday_bar = monday_mask & is_first_bar_of_day

    prev_close = df["close"].shift(1)
    monday_gap = df["open"] - prev_close

    # Hueco de apertura adverso (> k2 * ATR) en la primera barra del lunes:
    # en vez de salir ahí mismo (que coincidiría siempre con la salida normal
    # si no hay barras de domingo en los datos), se retrasa la salida una
    # barra para dejar que el "overshoot" del hueco se disipe. Esto hace que
    # k2 cambie de forma robusta qué barra dispara la salida, sin depender
    # de si el dataset incluye barras de domingo.
    gap_adverse_at_open = first_monday_bar & (monday_gap < -(k2 * atr))

    normal_exit = first_monday_bar & ~gap_adverse_at_open
    delayed_exit = gap_adverse_at_open.shift(1, fill_value=False)

    exits = (normal_exit | delayed_exit).fillna(False).astype(bool)

    return entries, exits