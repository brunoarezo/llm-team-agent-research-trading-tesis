import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 120, "int"),
    "margin_atr_mult": (0.2, 2.0, "float"),
    "atr_len": (10, 50, "int"),
    "exit_lookback": (5, 40, "int"),
}


def indicators(df, lookback, margin_atr_mult, atr_len, exit_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_len, min_periods=atr_len).mean()

    # Nivel del canal (máximo de N barras), excluyendo la barra actual
    channel_high = high.shift(1).rolling(lookback, min_periods=lookback).max()
    channel_high_atr = channel_high.shift(1)
    atr_shifted = atr.shift(1)

    breakout_level = channel_high_atr + margin_atr_mult * atr_shifted

    # Nivel corto de reconquista (mínimo de exit_lookback barras), excluyendo la actual
    exit_channel_low = low.shift(1).rolling(exit_lookback, min_periods=exit_lookback).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["channel_high"] = channel_high
    out["breakout_level"] = breakout_level
    out["exit_channel_low"] = exit_channel_low
    out["close"] = close
    return out


def generate_signals(df, lookback, margin_atr_mult, atr_len, exit_lookback):
    ind = indicators(df, lookback, margin_atr_mult, atr_len, exit_lookback)

    close = df["close"]

    entries = close > ind["breakout_level"]
    exits = close < ind["exit_channel_low"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits