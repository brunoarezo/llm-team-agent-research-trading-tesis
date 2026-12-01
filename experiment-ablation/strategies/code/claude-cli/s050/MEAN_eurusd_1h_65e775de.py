import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "k_entry": (0.2, 2.0, "float"),
    "k_stop": (0.2, 2.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_lookback": (10, 40, "int"),
}


def _london_range(df):
    """Rango de la sesion de Londres (07:00-12:00 UTC), calculado de forma
    causal: expanding max/min solo con barras ya cerradas dentro de la
    ventana horaria, luego propagado hacia adelante (ffill) dentro del
    mismo dia. No usa informacion futura: una vez termina la sesion de
    Londres (barra de las 11:00, que cubre hasta las 12:00) el valor queda
    congelado para el resto del dia."""
    hours = df.index.hour
    date = df.index.normalize()

    london_mask = pd.Series(hours, index=df.index).isin(range(7, 12))

    high_london = df["high"].where(london_mask)
    low_london = df["low"].where(london_mask)

    london_high = high_london.groupby(date).cummax()
    london_low = low_london.groupby(date).cummin()

    london_high = london_high.groupby(date).ffill()
    london_low = london_low.groupby(date).ffill()

    return london_high, london_low


def indicators(df, atr_period, k_entry, k_stop, vol_mult, vol_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    london_high, london_low = _london_range(df)
    london_mid = (london_high + london_low) / 2.0

    vol_ma = volume.rolling(window=vol_lookback, min_periods=vol_lookback).mean().shift(1)
    vol_ratio = volume / vol_ma

    entry_threshold = london_low - k_entry * atr
    stop_threshold = london_low - (k_entry + k_stop) * atr

    distance_to_threshold = (entry_threshold - close) / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["london_high"] = london_high
    out["london_low"] = london_low
    out["london_mid"] = london_mid
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["entry_threshold"] = entry_threshold
    out["stop_threshold"] = stop_threshold
    out["distance_to_threshold"] = distance_to_threshold

    return out


def generate_signals(df, atr_period, k_entry, k_stop, vol_mult, vol_lookback):
    ind = indicators(df, atr_period, k_entry, k_stop, vol_mult, vol_lookback)
    hour = pd.Series(df.index.hour, index=df.index)
    close = df["close"]
    volume = df["volume"]

    entry_window = hour.isin(range(13, 18))
    breakout = close < ind["entry_threshold"]
    volume_confirm = volume > (vol_mult * ind["vol_ma"])

    entries = entry_window & breakout & volume_confirm
    entries = entries.fillna(False)

    reverted_to_mid = close >= ind["london_mid"]
    session_close = hour == 20
    stopped_out = close < ind["stop_threshold"]

    exits = reverted_to_mid | session_close | stopped_out
    exits = exits.fillna(False)

    return entries, exits