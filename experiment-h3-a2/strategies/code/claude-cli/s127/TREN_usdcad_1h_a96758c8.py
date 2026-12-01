import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (20, 100, "int"),
    "exit_n": (5, 40, "int"),
    "slow_n": (20, 150, "int"),
    "slope_lag": (5, 40, "int"),
}


def indicators(df, don_n, exit_n, slow_n, slope_lag):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de entrada: máximo de las últimas don_n barras, excluyendo la actual
    entry_channel_high = high.shift(1).rolling(window=don_n, min_periods=don_n).max()

    # Canal de salida: mínimo de las últimas exit_n barras, excluyendo la actual
    exit_channel_low = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    # Media móvil de fondo y su valor rezagado para medir pendiente
    sma_slow = close.rolling(window=slow_n, min_periods=slow_n).mean()
    sma_slow_lagged = sma_slow.shift(slope_lag)
    slope = sma_slow - sma_slow_lagged

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["sma_slow"] = sma_slow
    out["sma_slow_lagged"] = sma_slow_lagged
    out["slope"] = slope
    return out


def generate_signals(df, don_n, exit_n, slow_n, slope_lag):
    ind = indicators(df, don_n, exit_n, slow_n, slope_lag)
    close = df["close"]

    breakout_up = close > ind["entry_channel_high"]
    slope_positive = ind["slope"] > 0
    slope_negative = ind["slope"] < 0
    breakdown = close < ind["exit_channel_low"]

    entries = (breakout_up & slope_positive).fillna(False)
    exits = (breakdown | slope_negative).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits