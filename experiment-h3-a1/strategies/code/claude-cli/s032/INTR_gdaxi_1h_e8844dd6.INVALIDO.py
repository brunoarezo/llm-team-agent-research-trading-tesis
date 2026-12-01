import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (1, 6, "int"),
    "n_atr": (5, 30, "int"),
    "rango_max": (0.2, 1.5, "float"),
    "hora_apertura": (6, 10, "int"),
    "hora_salida": (11, 18, "int"),
}


def _night_range(df, hora_apertura):
    idx = df.index
    day = idx.normalize()
    hour = idx.hour

    day_s = pd.Series(day, index=idx)
    hour_s = pd.Series(hour, index=idx)

    after_open = hour_s >= hora_apertura

    high = df["high"]
    low = df["low"]

    night_high_raw = high.where(~after_open)
    night_low_raw = low.where(~after_open)

    night_high = night_high_raw.groupby(day_s).cummax()
    night_low = night_low_raw.groupby(day_s).cummin()

    night_high = night_high.groupby(day_s).ffill()
    night_low = night_low.groupby(day_s).ffill()

    bars_since_open = after_open.astype(int).groupby(day_s).cumsum() - 1
    bars_since_open = bars_since_open.where(after_open)

    return night_high, night_low, bars_since_open, after_open


def indicators(df, n_barras, n_atr, rango_max, hora_apertura, hora_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    night_high, night_low, bars_since_open, after_open = _night_range(df, hora_apertura)
    night_range = night_high - night_low

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["night_range"] = night_range
    out["atr"] = atr
    out["bars_since_open"] = bars_since_open
    out["close_minus_night_high"] = close - night_high
    return out


def generate_signals(df, n_barras, n_atr, rango_max, hora_apertura, hora_salida):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    close = df["close"]

    ind = indicators(df, n_barras, n_atr, rango_max, hora_apertura, hora_salida)
    night_high = ind["night_high"]
    night_range = ind["night_range"]
    atr = ind["atr"]
    bars_since_open = ind["bars_since_open"]

    entry_bar = bars_since_open.eq(n_barras)
    narrow_night = night_range < (rango_max * atr)
    breakout = close > night_high

    entries = (entry_bar & narrow_night & breakout).fillna(False).astype(bool)

    time_exit = hour.eq(hora_salida)
    stop_exit = (close < night_high).fillna(False)

    exits = (time_exit | stop_exit).fillna(False)
    exits = (exits & ~entries).astype(bool)

    return entries, exits