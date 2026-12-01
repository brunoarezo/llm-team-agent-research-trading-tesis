import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 60, "int"),      # barras para el máximo de ruptura
    "L": (40, 150, "int"),     # periodo de la media larga (filtro de tendencia)
    "S": (2, 20, "int"),       # desplazamiento para medir la pendiente de la media larga
    "M": (5, 30, "int"),       # periodo de la media corta (salida)
}


def indicators(df, N, L, S, M):
    close = df["close"]
    high = df["high"]

    # Máximo de las N barras previas, excluyendo la barra actual (sin lookahead)
    rolling_high_prev = high.rolling(window=N, min_periods=N).max().shift(1)

    # Media larga y su valor S barras atrás -> pendiente
    sma_long = close.rolling(window=L, min_periods=L).mean()
    sma_long_shifted = sma_long.shift(S)
    slope_long = sma_long - sma_long_shifted

    # Media corta para la salida
    sma_short = close.rolling(window=M, min_periods=M).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_high_prev"] = rolling_high_prev
    out["sma_long"] = sma_long
    out["sma_long_shifted"] = sma_long_shifted
    out["slope_long"] = slope_long
    out["sma_short"] = sma_short
    return out


def generate_signals(df, N, L, S, M):
    close = df["close"]
    ind = indicators(df, N, L, S, M)

    breakout = close > ind["rolling_high_prev"]
    slope_positive = ind["slope_long"] > 0
    slope_negative = ind["slope_long"] < 0

    entries = (breakout & slope_positive).fillna(False)

    exit_short_ma = close < ind["sma_short"]
    exits = (exit_short_ma | slope_negative).fillna(False)

    return entries, exits