import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_ventana": (50, 300, "int"),
    "pct_compresion": (5.0, 50.0, "float"),
    "n_canal": (5, 60, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}

_HOLD_MAX = 60  # tope fijo de barras en posicion (~10 dias en 4h), no es parametro libre


def _percentile_rank(window):
    last = window[-1]
    return (window <= last).sum() / len(window) * 100.0


def indicators(df, n_atr, n_ventana, pct_compresion, n_canal, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # ATR simplificado: media movil del rango high-low, solo con datos pasados/actuales.
    atr = (high - low).rolling(window=n_atr, min_periods=n_atr).mean()

    # Percentil del ATR actual dentro de su propia ventana trailing (sin mirar al futuro).
    atr_percentile = atr.rolling(window=n_ventana, min_periods=n_ventana).apply(
        _percentile_rank, raw=True
    )

    compression = (atr_percentile < pct_compresion).astype(float)

    # Canal de ruptura: maximo de highs y minimo de lows de barras PREVIAS (shift(1) evita usar la barra actual).
    n_exit = max(2, n_canal // 2)
    rolling_high_prev = high.rolling(window=n_canal, min_periods=n_canal).max().shift(1)
    rolling_low_prev = low.rolling(window=n_exit, min_periods=n_exit).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["compression"] = compression
    out["rolling_high_prev"] = rolling_high_prev
    out["rolling_low_prev"] = rolling_low_prev
    return out


def generate_signals(df, n_atr, n_ventana, pct_compresion, n_canal, stop_atr):
    ind = indicators(df, n_atr, n_ventana, pct_compresion, n_canal, stop_atr)
    close = df["close"]

    compression_bool = ind["compression"].fillna(0.0) > 0.5
    # La compresion debe darse en la barra PREVIA a la ruptura.
    compression_prev = compression_bool.shift(1).fillna(False)

    breakout = close > ind["rolling_high_prev"]
    entries = (compression_prev & breakout).fillna(False).astype(bool)

    n = len(df)
    idx_arr = np.arange(n)

    # Precio de entrada de la posicion abierta mas reciente (propagado hacia adelante).
    entry_price_raw = pd.Series(np.where(entries.values, close.values, np.nan), index=df.index)
    entry_price = entry_price_raw.ffill()

    # Numero de barras transcurridas desde la ultima entrada.
    entry_bar_idx_raw = pd.Series(np.where(entries.values, idx_arr, np.nan), index=df.index)
    entry_bar_idx = entry_bar_idx_raw.ffill()
    bars_since_entry = idx_arr - entry_bar_idx.values

    atr_now = ind["atr"]
    stop_level = entry_price - stop_atr * atr_now

    exit_channel = close < ind["rolling_low_prev"]
    exit_stop = close < stop_level
    exit_time = pd.Series(bars_since_entry >= _HOLD_MAX, index=df.index) & entry_bar_idx.notna()

    exits = (exit_channel.fillna(False) | exit_stop.fillna(False) | exit_time.fillna(False)).astype(bool)

    return entries, exits