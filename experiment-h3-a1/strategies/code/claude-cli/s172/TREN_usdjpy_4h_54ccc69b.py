import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (20, 60, "int"),
    "M": (60, 200, "int"),
    "slope_lookback": (10, 60, "int"),
    "K": (5, 30, "int"),
    "N_exit": (10, 40, "int"),
}


def indicators(df, N, M, slope_lookback, K, N_exit):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de las últimas N barras, EXCLUYENDO la barra actual
    # (rolling max calculado hasta t-1, desplazado a la posición t).
    donchian_high = high.rolling(window=N, min_periods=N).max().shift(1)

    # Mínimo de las últimas N_exit barras, EXCLUYENDO la barra actual.
    donchian_low_exit = low.rolling(window=N_exit, min_periods=N_exit).min().shift(1)

    # Media móvil lenta (filtro de tendencia) y su valor pasado, para pendiente.
    sma_slow = close.rolling(window=M, min_periods=M).mean()
    sma_slow_prev = sma_slow.shift(slope_lookback)
    sma_slow_slope = sma_slow - sma_slow_prev

    # Media móvil rápida usada como gatillo de salida.
    sma_fast = close.rolling(window=K, min_periods=K).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
            "sma_slow": sma_slow,
            "sma_slow_prev": sma_slow_prev,
            "sma_slow_slope": sma_slow_slope,
            "sma_fast": sma_fast,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, M, slope_lookback, K, N_exit):
    ind = indicators(df, N, M, slope_lookback, K, N_exit)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    trend_up = close > ind["sma_slow"]
    slope_positive = ind["sma_slow_slope"] > 0

    entries = breakout_up & trend_up & slope_positive
    entries = entries.fillna(False)

    exit_fast_cross = close < ind["sma_fast"]
    exit_low_break = close < ind["donchian_low_exit"]

    exits = exit_fast_cross | exit_low_break
    exits = exits.fillna(False)

    return entries, exits