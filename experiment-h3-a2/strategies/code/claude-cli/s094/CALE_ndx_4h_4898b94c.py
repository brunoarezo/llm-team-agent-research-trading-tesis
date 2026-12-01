import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "umbral_sobreextension": (0.5, 5.0, "float"),
    "objetivo_atr": (0.5, 5.0, "float"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    return atr


def _session_close_hour(df):
    # Constante estructural del calendario de sesion (hora de la ultima barra
    # del dia), derivada solo de las marcas de tiempo del indice, no de precios
    # ni de barras futuras. Equivale a conocer de antemano el horario de cierre
    # del mercado.
    return int(pd.Series(df.index.hour).max())


def _week_start(df):
    # Fecha del lunes de cada semana, calculada de forma puramente aritmetica
    # sobre el indice de tiempo (sin mirar barras futuras).
    return pd.Series(
        df.index.normalize() - pd.to_timedelta(df.index.weekday, unit="D"),
        index=df.index,
    )


def indicators(df, atr_period, umbral_sobreextension, objetivo_atr):
    close = df["close"]
    atr = _atr(df, atr_period)

    close_hour = _session_close_hour(df)
    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_tuesday_close = (weekday == 1) & (hour == close_hour)

    week_key = _week_start(df)

    # Apertura del lunes de cada semana (ya ocurrida antes del cierre del
    # martes/jueves de esa misma semana).
    monday_open = df["open"].groupby(week_key).transform("first")

    # Precio de cierre del martes, propagado hacia adelante SOLO dentro de la
    # misma semana con un ffill causal (nunca bfill/interpolate).
    tue_close_marker = close.where(is_tuesday_close)
    entry_price = tue_close_marker.groupby(week_key).transform(lambda s: s.ffill())

    return_mon_tue_atr = (close - monday_open) / atr
    return_since_entry_atr = (close - entry_price) / atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "monday_open": monday_open,
            "entry_price": entry_price,
            "return_mon_tue_atr": return_mon_tue_atr,
            "return_since_entry_atr": return_since_entry_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, umbral_sobreextension, objetivo_atr):
    ind = indicators(df, atr_period, umbral_sobreextension, objetivo_atr)

    close_hour = _session_close_hour(df)
    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_tuesday_close = (weekday == 1) & (hour == close_hour)
    is_thursday_close = (weekday == 3) & (hour == close_hour)

    atr_ready = ind["atr"].notna()
    not_overextended = ind["return_mon_tue_atr"].abs() <= umbral_sobreextension

    entries = is_tuesday_close & not_overextended & atr_ready

    early_target_hit = ind["return_since_entry_atr"] >= objetivo_atr
    in_trade_week = ind["entry_price"].notna()

    exits = (is_thursday_close | early_target_hit) & in_trade_week

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits