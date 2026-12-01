import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (10, 40, "int"),      # barras de 15min para aproximar el ATR diario
    "gap_min": (0.1, 2.0, "float"),     # hueco mínimo (en múltiplos de ATR) para considerarlo flujo forzado
    "gap_max": (1.5, 6.0, "float"),     # hueco máximo: por encima, se descarta como posible exceso/noticia extrema
    "hold_bars": (4, 12, "int"),        # barras de 15min mantenidas tras la entrada (1h-3h)
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _day_key(df):
    # Clave de sesión (día natural de cada barra), sin usar información futura.
    return pd.Series(df.index.floor("D"), index=df.index)


def _first_bar_flag(day_key):
    first_bar = day_key.ne(day_key.shift(1))
    first_bar.iloc[0] = True
    return first_bar


def indicators(df, atr_period, gap_min, gap_max, hold_bars):
    day_key = _day_key(df)
    first_bar = _first_bar_flag(day_key)

    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # El ATR usado para normalizar el hueco de apertura es el último ATR
    # conocido ANTES de la barra actual (causal: no usa la propia barra de gap).
    atr_prev = atr.shift(1)

    prev_close = df["close"].shift(1)
    # gap solo tiene sentido en la primera barra de cada sesión; en el resto, NaN.
    raw_gap = (df["open"] - prev_close) / atr_prev
    gap = raw_gap.where(first_bar)

    bar_range = df["close"] - df["open"]

    out = pd.DataFrame(
        {
            "atr": atr,
            "gap": gap,
            "first_bar": first_bar.astype(float),
            "bar_range": bar_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, gap_min, gap_max, hold_bars):
    day_key = _day_key(df)
    first_bar = _first_bar_flag(day_key)

    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    prev_close = df["close"].shift(1)
    raw_gap = (df["open"] - prev_close) / atr_prev
    gap = raw_gap.where(first_bar)

    bar_bullish = df["close"] > df["open"]

    # Entrada: primera barra de la sesión, hueco alcista significativo
    # respecto al ATR reciente, y la propia barra confirma que el flujo
    # forzado sigue vivo (cierra por encima de su apertura).
    entries = (
        first_bar
        & (gap > gap_min)
        & (gap <= gap_max)
        & bar_bullish
    ).fillna(False)

    # Contador de barras dentro de la sesión (0 = primera barra = posible entrada)
    day_cumcount = day_key.groupby(day_key).cumcount()
    day_cumcount = pd.Series(day_cumcount.values, index=df.index)

    # Mínimo de la barra de entrada, propagado hacia adelante solo dentro del
    # mismo día (causal: cada barra solo conoce mínimos ya observados).
    entry_low_raw = df["low"].where(entries)
    entry_low = entry_low_raw.groupby(day_key).ffill()
    has_entry_today = entry_low.notna()

    # Salida por tiempo: hold_bars barras (1-3h) después de la entrada.
    exit_hold = has_entry_today & (day_cumcount == hold_bars)

    # Salida por relleno del hueco: el precio cae por debajo del mínimo de
    # la barra de entrada (se excluye la propia barra de entrada, cumcount>=1).
    exit_stop = has_entry_today & (day_cumcount >= 1) & (df["low"] <= entry_low)

    exits = (exit_hold | exit_stop).fillna(False)

    return entries.astype(bool), exits.astype(bool)