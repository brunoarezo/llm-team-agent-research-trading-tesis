import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 60, "int"),
    "ma_n": (10, 50, "int"),
    "slope_lag": (3, 20, "int"),
    "exit_n": (10, 40, "int"),
}


def indicators(df, donchian_n, ma_n, slope_lag, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de ruptura alcista: máximo de las `donchian_n` velas previas,
    # excluyendo la vela actual (shift(1) evita mirar el propio cierre).
    donchian_upper = high.rolling(donchian_n).max().shift(1)

    # Canal de salida: mínimo de las `exit_n` velas previas, excluyendo la actual.
    donchian_lower_exit = low.rolling(exit_n).min().shift(1)

    # Media móvil de tendencia y su valor `slope_lag` barras atrás, para
    # medir pendiente sin usar información futura.
    sma = close.rolling(ma_n).mean()
    sma_lagged = sma.shift(slope_lag)
    slope = sma - sma_lagged

    out = pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "donchian_lower_exit": donchian_lower_exit,
            "sma": sma,
            "sma_lagged": sma_lagged,
            "slope": slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, ma_n, slope_lag, exit_n):
    ind = indicators(df, donchian_n, ma_n, slope_lag, exit_n)
    close = df["close"]

    breakout = close > ind["donchian_upper"]
    positive_slope = ind["slope"] > 0
    above_ma = close > ind["sma"]

    entries = breakout & positive_slope & above_ma
    entries = entries.fillna(False)

    exit_breakdown = close < ind["donchian_lower_exit"]
    below_ma = close < ind["sma"]

    exits = exit_breakdown | below_ma
    exits = exits.fillna(False)

    return entries, exits