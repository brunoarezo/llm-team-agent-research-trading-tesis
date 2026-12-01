import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (40, 200, "int"),        # ventana de la SMA de tendencia de largo plazo
    "fast_n": (5, 30, "int"),           # ventana de la EMA rápida usada para timing de entrada/salida
    "pullback_atr": (0.3, 2.5, "float"),# profundidad máxima del retroceso, en múltiplos de ATR
    "atr_n": (7, 30, "int"),            # ventana del ATR
    "hold_max": (10, 80, "int"),        # barras máximas en posición antes de forzar salida
}


def indicators(df, trend_n, fast_n, pullback_atr, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ref_lag = max(int(trend_n // 4), 1)

    # SMA de tendencia de largo plazo y su valor de referencia hace trend_n/4 barras
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_trend_ref = sma_trend.shift(ref_lag)

    # EMA rápida usada para detectar el retroceso somero y la reentrada en tendencia
    ema_fast = close.ewm(span=fast_n, adjust=False).mean()

    # ATR causal (Wilder simplificado con media móvil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Máximo reciente (causal, ventana corta) y profundidad del retroceso desde ese máximo
    recent_max = close.rolling(ref_lag, min_periods=1).max()
    pullback_depth = recent_max - close

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "sma_trend_ref": sma_trend_ref,
            "ema_fast": ema_fast,
            "atr": atr,
            "recent_max": recent_max,
            "pullback_depth": pullback_depth,
            "pullback_threshold": pullback_atr * atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, fast_n, pullback_atr, atr_n, hold_max):
    close = df["close"]
    ind = indicators(df, trend_n, fast_n, pullback_atr, atr_n, hold_max)

    # Condición de tendencia alcista de largo plazo confirmada
    uptrend = (close > ind["sma_trend"]) & (ind["sma_trend"] > ind["sma_trend_ref"])

    # Cruce hacia abajo de la EMA rápida en la barra actual (retroceso somero comenzando)
    ema_fast_prev = ind["ema_fast"].shift(1)
    close_prev = close.shift(1)
    cross_below_fast = (close < ind["ema_fast"]) & (close_prev >= ema_fast_prev)

    # El retroceso desde el máximo reciente debe ser somero (menor que el umbral de ATR)
    shallow_pullback = ind["pullback_depth"] < ind["pullback_threshold"]

    entries = (uptrend & cross_below_fast & shallow_pullback).fillna(False)

    # --- Salida ---
    # 1) reentrada confirmada: dos cierres consecutivos por encima de la EMA rápida
    above_fast = close > ind["ema_fast"]
    above_fast_2bars = above_fast & above_fast.shift(1).fillna(False)

    # 2) invalidación de la tendencia de largo plazo
    trend_invalid = close < ind["sma_trend"]

    # 3) salida por tiempo máximo en posición, calculada de forma causal:
    #    se propaga hacia adelante el índice de la última entrada conocida
    n = len(df)
    bar_idx = np.arange(n)
    entry_positions = np.where(entries.to_numpy(), bar_idx, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = bar_idx - last_entry_idx.to_numpy()
    hold_exceeded = pd.Series(bars_since_entry >= hold_max, index=df.index)
    hold_exceeded = hold_exceeded & last_entry_idx.notna()

    exits = (above_fast_2bars | trend_invalid | hold_exceeded).fillna(False)

    return entries, exits