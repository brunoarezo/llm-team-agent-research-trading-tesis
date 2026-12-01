import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "rango_max": (0.3, 3.0, "float"),
    "stop_atr": (0.2, 3.0, "float"),
    "h_ini_lon": (4, 11, "int"),
    "h_cierre": (14, 23, "int"),
}


def indicators(df, n_atr, rango_max, stop_atr, h_ini_lon, h_cierre):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    day_key = df.index.floor("D")

    # Sesión asiática fijada en [00:00, h_ini_lon) del mismo día.
    is_asia = hour < h_ini_lon

    # Rango asiático: máximo/mínimo acumulado dentro de la ventana asiática,
    # propagado hacia adelante (ffill) una vez cerrada esa ventana. Todo el
    # cálculo es causal: cummax/cumsum/ffill solo miran hacia atrás.
    asia_high_raw = high.where(is_asia)
    asia_low_raw = low.where(is_asia)
    asian_high = asia_high_raw.groupby(day_key).cummax()
    asian_high = asian_high.groupby(day_key).ffill()
    asian_low = asia_low_raw.groupby(day_key).cummin()
    asian_low = asian_low.groupby(day_key).ffill()
    asian_range = asian_high - asian_low

    # ATR "congelado" en la última barra asiática cerrada, propagado hacia
    # la sesión de Londres: es el ATR disponible justo antes de la apertura.
    atr_asia_raw = atr.where(is_asia)
    atr_open = atr_asia_raw.groupby(day_key).ffill()

    stop_level = asian_high - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_open"] = atr_open
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_range"] = asian_range
    out["stop_level"] = stop_level
    out["hour"] = hour
    return out


def generate_signals(df, n_atr, rango_max, stop_atr, h_ini_lon, h_cierre):
    ind = indicators(df, n_atr, rango_max, stop_atr, h_ini_lon, h_cierre)
    day_key = df.index.floor("D")
    close = df["close"]

    in_london_entry_window = (ind["hour"] >= h_ini_lon) & (ind["hour"] < h_cierre)
    compressed_range = ind["asian_range"] < (rango_max * ind["atr_open"])
    breakout = close > ind["asian_high"]

    raw_entry = (
        in_london_entry_window
        & compressed_range
        & breakout
        & ind["asian_range"].notna()
        & ind["atr_open"].notna()
    )

    # Un único disparo por día: solo la primera barra que cumple la condición.
    entries = raw_entry & (raw_entry.groupby(day_key).cumsum() == 1)
    entries = entries.fillna(False)

    time_exit = ind["hour"] == h_cierre
    stop_exit = (close < ind["stop_level"]) & ind["stop_level"].notna()

    exits = (time_exit | stop_exit).fillna(False)

    return entries, exits