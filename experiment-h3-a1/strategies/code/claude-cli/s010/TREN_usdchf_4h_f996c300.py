import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (15, 60, "int"),
    "exit_lookback": (5, 30, "int"),
    "atr_fast": (10, 35, "int"),
    "atr_slow": (60, 150, "int"),
}


def indicators(df, entry_lookback, exit_lookback, atr_fast, atr_slow):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Máximo/mínimo de cierres pasados (excluyendo la barra actual)
    entry_high = close.shift(1).rolling(entry_lookback).max()
    exit_low = close.shift(1).rolling(exit_lookback).min()

    # True range y ATR rápido/lento para medir aceleración de volatilidad
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_fast_series = tr.rolling(atr_fast).mean()
    atr_slow_series = tr.rolling(atr_slow).mean()
    atr_ratio = atr_fast_series / atr_slow_series

    out = pd.DataFrame(index=df.index)
    out["entry_high"] = entry_high
    out["exit_low"] = exit_low
    out["atr_fast"] = atr_fast_series
    out["atr_slow"] = atr_slow_series
    out["atr_ratio"] = atr_ratio
    return out


def generate_signals(df, entry_lookback, exit_lookback, atr_fast, atr_slow):
    ind = indicators(df, entry_lookback, exit_lookback, atr_fast, atr_slow)
    close = df["close"]

    breakout = close > ind["entry_high"]
    acceleration = ind["atr_fast"] > ind["atr_slow"]

    entries = (breakout & acceleration).fillna(False)
    exits = (close < ind["exit_low"]).fillna(False)

    return entries, exits