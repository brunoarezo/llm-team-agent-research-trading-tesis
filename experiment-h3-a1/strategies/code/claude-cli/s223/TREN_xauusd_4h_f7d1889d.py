import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_entry": (20, 60, "int"),
    "n_filter": (50, 150, "int"),
    "m_exit": (10, 35, "int"),
    "atr_n": (7, 28, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, n_entry, n_filter, m_exit, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de ruptura de entrada: máximo de los n_entry máximos anteriores (excluye la barra actual)
    donchian_high_entry = high.rolling(n_entry).max().shift(1)

    # Filtro de tendencia: media móvil simple
    sma_filter = close.rolling(n_filter).mean()

    # Canal de salida (trailing): mínimo de los m_exit mínimos anteriores (excluye la barra actual)
    donchian_low_exit = low.rolling(m_exit).min().shift(1)

    # ATR clásico (Wilder simplificado con media móvil simple del true range)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["sma_filter"] = sma_filter
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["atr_mult_value"] = atr * atr_mult
    return out


def generate_signals(df, n_entry, n_filter, m_exit, atr_n, atr_mult):
    close = df["close"]
    ind = indicators(df, n_entry, n_filter, m_exit, atr_n, atr_mult)

    donchian_high_entry = ind["donchian_high_entry"]
    sma_filter = ind["sma_filter"]
    donchian_low_exit = ind["donchian_low_exit"]
    atr_mult_value = ind["atr_mult_value"]

    # --- Entradas ---
    breakout = close > donchian_high_entry
    trend_ok = close > sma_filter
    entries = (breakout & trend_ok).fillna(False)

    # --- Salidas ---
    # Precio de entrada = close de la barra donde se generó la señal (referencia para el stop de volatilidad).
    # Se propaga hacia adelante desde la última entrada activa, sin usar información futura.
    entry_price = close.where(entries).ffill()
    atr_at_entry = atr_mult_value.where(entries).ffill()

    channel_exit = close < donchian_low_exit
    vol_stop_exit = close < (entry_price - atr_at_entry)

    exits = (channel_exit | vol_stop_exit).fillna(False)

    return entries, exits