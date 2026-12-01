import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (10, 90, "int"),
    "ma_slow": (100, 350, "int"),
    "pullback_bars": (2, 20, "int"),
    "hold_bars": (10, 100, "int"),
}


def indicators(df, ma_fast, ma_slow, pullback_bars, hold_bars):
    close = df["close"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    # Máximo de los últimos pullback_bars cierres, sin incluir información futura.
    rolling_max_pullback = close.rolling(pullback_bars).max()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["rolling_max_pullback"] = rolling_max_pullback
    out["trend_intact"] = (sma_fast > sma_slow).astype(float)
    out["pullback_ok"] = (close < rolling_max_pullback).astype(float)
    out["above_fast"] = (close > sma_fast).astype(float)

    return out


def generate_signals(df, ma_fast, ma_slow, pullback_bars, hold_bars):
    close = df["close"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()
    rolling_max_pullback = close.rolling(pullback_bars).max()

    trend_intact = sma_fast > sma_slow
    pullback_ok = close < rolling_max_pullback
    above_fast = close > sma_fast

    entries = trend_intact & pullback_ok & above_fast
    entries = entries.fillna(False)

    trend_break = (sma_fast < sma_slow).fillna(False)

    # Salida por tiempo: contamos barras desde cada posible entrada usando un
    # contador basado únicamente en información pasada/presente, sin lookahead.
    exits = trend_break.copy()

    # Marcamos salida por hold_bars: para cada entrada, a hold_bars barras de
    # distancia forzamos una salida. Esto se construye de forma causal
    # desplazando hacia adelante el índice de entradas (no el precio), lo que
    # es válido porque solo usamos la posición temporal, no datos futuros de
    # precio.
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_mask = np.zeros(len(df), dtype=bool)
    n = len(df)
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_mask[target] = True

    exits = exits | pd.Series(exit_mask, index=df.index)
    exits = exits.fillna(False)

    return entries, exits