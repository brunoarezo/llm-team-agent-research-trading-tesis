import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "sma_long": (30, 150, "int"),
    "slope_lag": (5, 40, "int"),
    "donchian_exit": (5, 40, "int"),
}


def indicators(df, donchian_n, sma_long, slope_lag, donchian_exit):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian de entrada: máximo de las 'donchian_n' barras previas
    # (se excluye la barra actual con shift(1) para no usar información futura).
    donchian_high_entry = high.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()

    # Media móvil larga y su valor 'slope_lag' barras atrás, para medir pendiente.
    sma_long_series = close.rolling(window=sma_long, min_periods=sma_long).mean()
    sma_long_lagged = sma_long_series.shift(slope_lag)
    sma_slope = sma_long_series - sma_long_lagged

    # Canal de Donchian opuesto para la salida: mínimo de las 'donchian_exit'
    # barras previas (también excluyendo la barra actual).
    donchian_low_exit = low.shift(1).rolling(window=donchian_exit, min_periods=donchian_exit).min()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["sma_long"] = sma_long_series
    out["sma_long_lagged"] = sma_long_lagged
    out["sma_slope"] = sma_slope
    out["donchian_low_exit"] = donchian_low_exit
    return out


def generate_signals(df, donchian_n, sma_long, slope_lag, donchian_exit):
    ind = indicators(df, donchian_n, sma_long, slope_lag, donchian_exit)
    close = df["close"]

    entries = (
        (close > ind["donchian_high_entry"])
        & (ind["sma_slope"] > 0)
        & (close > ind["sma_long"])
    ).fillna(False)

    exits = (
        (close < ind["donchian_low_exit"])
        | (close < ind["sma_long"])
    ).fillna(False)

    return entries, exits