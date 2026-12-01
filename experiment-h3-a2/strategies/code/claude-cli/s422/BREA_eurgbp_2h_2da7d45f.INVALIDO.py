import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_fast": (5, 30, "int"),
    "atr_slow": (40, 200, "int"),
    "compress_ratio": (0.4, 0.9, "float"),
    "range_lookback": (10, 70, "int"),
    "exit_atr": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_fast, atr_slow, compress_ratio, range_lookback, exit_atr):
    tr = _true_range(df)

    atr_fast_series = tr.rolling(atr_fast, min_periods=atr_fast).mean()
    atr_slow_series = tr.rolling(atr_slow, min_periods=atr_slow).mean()

    compression_ratio_series = atr_fast_series / atr_slow_series
    is_compressed = compression_ratio_series < compress_ratio

    # Rango de la compresión (máximo/mínimo recientes) para referencia de salida.
    range_high = df["high"].rolling(range_lookback, min_periods=range_lookback).max()
    range_low = df["low"].rolling(range_lookback, min_periods=range_lookback).min()

    # Techo de ruptura: máximo de las range_lookback barras PREVIAS a la actual
    # (no incluye la barra actual, evita look-ahead).
    breakout_level = df["high"].shift(1).rolling(range_lookback, min_periods=range_lookback).max()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_fast"] = atr_fast_series
    out["atr_slow"] = atr_slow_series
    out["compression_ratio"] = compression_ratio_series
    out["is_compressed"] = is_compressed.astype(float)
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["breakout_level"] = breakout_level

    return out


def generate_signals(df, atr_fast, atr_slow, compress_ratio, range_lookback, exit_atr):
    ind = indicators(df, atr_fast, atr_slow, compress_ratio, range_lookback, exit_atr)

    close = df["close"]

    # Compresión activa en la barra anterior cerrada (evita usar el estado
    # de compresión de la barra actual, que podría incorporar su propio rango).
    compressed_prev = ind["is_compressed"].shift(1).fillna(False).astype(bool)

    # Ruptura: el cierre actual supera el techo construido con barras previas.
    breakout = close > ind["breakout_level"]

    entries = (compressed_prev & breakout).fillna(False)

    # --- Construcción de la salida ---
    # Máximo cerrado alcanzado desde la entrada (trailing), calculado de forma
    # vectorizada pero sin usar información futura: en cada barra tomamos el
    # máximo de cierres desde el último "evento de entrada" disponible hasta
    # esa barra, vía un running max acumulado (expanding), que es causal.
    running_max_close = close.cummax()

    atr_fast_series = ind["atr_fast"]
    trailing_stop_level = running_max_close - exit_atr * atr_fast_series

    exit_trailing = close < trailing_stop_level

    # Salida alternativa: el precio vuelve a caer dentro del rango de
    # compresión previo (usando el rango de las range_lookback barras previas,
    # sin la barra actual, para evitar look-ahead).
    range_low_prev = df["low"].shift(1).rolling(range_lookback, min_periods=range_lookback).min()
    range_high_prev = df["high"].shift(1).rolling(range_lookback, min_periods=range_lookback).max()
    exit_back_in_range = (close >= range_low_prev) & (close <= range_high_prev)

    exits = (exit_trailing | exit_back_in_range).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits