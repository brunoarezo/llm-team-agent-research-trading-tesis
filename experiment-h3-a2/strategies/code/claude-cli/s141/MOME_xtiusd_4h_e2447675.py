import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),        # canal de entrada (ruptura de máximo)
    "sma_fast": (5, 50, "int"),      # media rápida para filtro de pendiente
    "sma_slow": (20, 120, "int"),    # media lenta para filtro de pendiente
    "exit_n": (5, 40, "int"),        # canal de salida (mínimo, más corto que don_n)
}


def indicators(df, don_n, sma_fast, sma_slow, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de Donchian de entrada: máximo de las 'don_n' barras cerradas
    # previas, excluyendo la barra actual (shift(1) evita mirar al futuro).
    donchian_high_entry = high.rolling(window=don_n, min_periods=don_n).max().shift(1)

    # Canal de Donchian de salida: mínimo de las 'exit_n' barras cerradas
    # previas, excluyendo la barra actual.
    donchian_low_exit = low.rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    # Medias móviles simples para el filtro de pendiente de fondo.
    sma_fast_line = close.rolling(window=sma_fast, min_periods=sma_fast).mean()
    sma_slow_line = close.rolling(window=sma_slow, min_periods=sma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_fast"] = sma_fast_line
    out["sma_slow"] = sma_slow_line
    out["slope_filter"] = sma_fast_line - sma_slow_line
    return out


def generate_signals(df, don_n, sma_fast, sma_slow, exit_n):
    ind = indicators(df, don_n, sma_fast, sma_slow, exit_n)
    close = df["close"]

    breakout = close > ind["donchian_high_entry"]
    positive_slope = ind["sma_fast"] > ind["sma_slow"]

    entries = (breakout & positive_slope).fillna(False)

    breakdown = close < ind["donchian_low_exit"]
    slope_cross_down = ind["sma_fast"] < ind["sma_slow"]

    exits = (breakdown | slope_cross_down).fillna(False)

    return entries, exits