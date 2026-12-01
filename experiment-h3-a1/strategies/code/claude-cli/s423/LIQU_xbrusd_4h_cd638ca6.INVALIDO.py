import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "last_bars": (1, 5, "int"),
    "weak_atr": (0.0, 1.5, "float"),
    "atr_window": (10, 60, "int"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, entry_hour, last_bars, weak_atr, atr_window, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True range y ATR (solo con datos pasados y la barra actual cerrada)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_window, min_periods=atr_window).mean()

    # Variacion de precio acumulada en las ultimas last_bars barras (solo pasado)
    price_change = close - close.shift(last_bars)

    hour_match = (df.index.hour == entry_hour)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["price_change"] = price_change
    out["threshold"] = weak_atr * atr
    out["hour_match"] = hour_match.astype(float)
    return out


def generate_signals(df, entry_hour, last_bars, weak_atr, atr_window, hold_bars):
    ind = indicators(df, entry_hour, last_bars, weak_atr, atr_window, hold_bars)

    price_change = ind["price_change"]
    threshold = ind["threshold"]
    hour_match = ind["hour_match"] > 0.5

    valid = price_change.notna() & threshold.notna()

    weak_close = valid & (price_change < 0) & (price_change.abs() > threshold)

    entries = (hour_match & weak_close).fillna(False)

    # Salida hold_bars barras despues de cada entrada (solo informacion pasada)
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits