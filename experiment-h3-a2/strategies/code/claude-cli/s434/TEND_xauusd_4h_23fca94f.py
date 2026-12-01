import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_bars": (60, 400, "int"),
    "fast_atr": (5, 30, "int"),
    "slow_atr": (40, 240, "int"),
    "comp_ratio": (0.45, 0.95, "float"),
    "coil_bars": (6, 48, "int"),
}


def _atr(high, low, close, period):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, trend_bars, fast_atr, slow_atr, comp_ratio, coil_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_bars, min_periods=trend_bars).mean()
    shift_n = max(1, trend_bars // 3)
    sma_trend_prev = sma_trend.shift(shift_n)

    atr_fast = _atr(high, low, close, fast_atr)
    atr_slow = _atr(high, low, close, slow_atr)
    comp = atr_fast / atr_slow

    # máximo de cierres de las coil_bars barras previas, excluyendo la actual
    prior_close_max = close.shift(1).rolling(coil_bars, min_periods=coil_bars).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["atr_fast"] = atr_fast
    out["atr_slow"] = atr_slow
    out["comp_ratio_val"] = comp
    out["prior_close_max"] = prior_close_max
    out["close"] = close
    return out


def generate_signals(df, trend_bars, fast_atr, slow_atr, comp_ratio, coil_bars):
    ind = indicators(df, trend_bars, fast_atr, slow_atr, comp_ratio, coil_bars)
    close = df["close"]

    trend_up = (close > ind["sma_trend"]) & (ind["sma_trend"] > ind["sma_trend_prev"])
    compression = ind["comp_ratio_val"] <= comp_ratio
    breakout = close > ind["prior_close_max"]

    entries = (trend_up & compression & breakout).fillna(False)

    # Salida por tendencia perdida (el trailing por ATR y el límite de barras
    # se aplican en la capa de backtest con estado; aquí exponemos la condición
    # de salida "dura" basada en la media de tendencia, que no requiere estado).
    exits = (close < ind["sma_trend"]).fillna(False)

    return entries, exits