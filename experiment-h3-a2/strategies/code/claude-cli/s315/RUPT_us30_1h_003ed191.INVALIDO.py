import pandas as pd
import numpy as np

PARAM_SPACE = {
    "on_bars": (8, 40, "int"),
    "atr_n": (5, 30, "int"),
    "rango_max": (0.3, 1.5, "float"),
    "trend_n": (10, 80, "int"),
}

# Horas fijas de la sesión de EE. UU. (hora del índice de las barras, asumiendo
# que el proveedor de datos entrega el horario alineado a la sesión del CFD).
_US_OPEN_HOUR = 14   # primera barra 1h de la sesión estadounidense
_US_CLOSE_HOUR = 20  # última barra 1h de la sesión estadounidense


def indicators(df, on_bars, atr_n, rango_max, trend_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hour = pd.Series(df.index.hour, index=df.index)
    is_first_us_bar = (hour == _US_OPEN_HOUR)
    is_last_us_bar = (hour == _US_CLOSE_HOUR)

    # ATR causal (True Range de la propia barra cerrada, sin usar barras futuras)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Rango overnight: extremos de las `on_bars` barras previas a la barra actual
    # (rolling + shift(1) => nunca incluye la barra en curso).
    roll_max = high.rolling(on_bars).max().shift(1)
    roll_min = low.rolling(on_bars).min().shift(1)

    # Se fija el valor en la primera barra de la sesión de EE. UU. y se mantiene
    # constante durante el resto del día (ffill es causal: solo propaga hacia
    # adelante en el tiempo, nunca usa información futura).
    day = pd.Series(df.index.normalize(), index=df.index)
    max_on_raw = roll_max.where(is_first_us_bar)
    min_on_raw = roll_min.where(is_first_us_bar)
    max_on = max_on_raw.groupby(day).ffill()
    min_on = min_on_raw.groupby(day).ffill()

    range_on = max_on - min_on
    range_ratio = range_on / atr

    sma_trend = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["max_on"] = max_on
    out["min_on"] = min_on
    out["range_ratio"] = range_ratio
    out["sma_trend"] = sma_trend
    out["is_first_us_bar"] = is_first_us_bar.astype(float)
    out["is_last_us_bar"] = is_last_us_bar.astype(float)
    return out


def generate_signals(df, on_bars, atr_n, rango_max, trend_n):
    ind = indicators(df, on_bars, atr_n, rango_max, trend_n)
    close = df["close"]

    is_first_us_bar = ind["is_first_us_bar"] > 0.5
    is_last_us_bar = ind["is_last_us_bar"] > 0.5

    narrow_range = ind["range_ratio"] < rango_max
    breakout_up = close > ind["max_on"]
    trend_ok = close > ind["sma_trend"]

    entries = (is_first_us_bar & breakout_up & narrow_range & trend_ok).fillna(False)

    stop_break = close < ind["min_on"]
    exits = (is_last_us_bar | stop_break).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits