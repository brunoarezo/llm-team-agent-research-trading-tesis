import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_n": (10, 80, "int"),
    "rsi_n": (5, 30, "int"),
    "rsi_low": (25.0, 55.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def _rsi(close, rsi_n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=rsi_n, min_periods=rsi_n).mean()
    avg_loss = loss.rolling(window=rsi_n, min_periods=rsi_n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def indicators(df, trend_n, rsi_n, rsi_low, hold_bars):
    close = df["close"]

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()
    rsi = _rsi(close, rsi_n)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["rsi"] = rsi
    out["rsi_low_threshold"] = rsi_low
    return out


def generate_signals(df, trend_n, rsi_n, rsi_low, hold_bars):
    close = df["close"]

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()
    rsi = _rsi(close, rsi_n)

    uptrend = close > sma_trend
    pullback = rsi < rsi_low

    entries = (uptrend & pullback).fillna(False).astype(bool)

    # Salida por ruptura de estructura: el cierre pierde la media de tendencia.
    trend_break = (close < sma_trend).fillna(False).astype(bool)

    # Salida por tiempo fijo: hold_bars barras después de cada entrada.
    # shift(hold_bars) es un desplazamiento hacia adelante (usa entradas
    # pasadas para marcar una salida futura), no introduce información
    # posterior a la barra actual.
    exit_by_time = entries.shift(hold_bars, fill_value=False).astype(bool)

    exits = (trend_break | exit_by_time).fillna(False).astype(bool)

    return entries, exits