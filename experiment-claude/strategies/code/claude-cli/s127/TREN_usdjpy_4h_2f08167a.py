import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 100, "int"),
    "exit_n": (10, 60, "int"),
    "slope_n": (20, 100, "int"),
    "slope_lag": (5, 40, "int"),
}


def indicators(df, donchian_n, exit_n, slope_n, slope_lag):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian de entrada: máximo de las `donchian_n` barras previas,
    # sin incluir la barra actual (shift(1) tras el rolling).
    donchian_high_entry = high.rolling(donchian_n).max().shift(1)

    # Canal opuesto de salida: mínimo de las `exit_n` barras previas,
    # sin incluir la barra actual.
    donchian_low_exit = low.rolling(exit_n).min().shift(1)

    # Media móvil de largo plazo y su valor `slope_lag` barras atrás,
    # para confirmar pendiente positiva.
    sma_slope = close.rolling(slope_n).mean()
    sma_slope_lagged = sma_slope.shift(slope_lag)
    sma_slope_diff = sma_slope - sma_slope_lagged

    out = pd.DataFrame(
        {
            "donchian_high_entry": donchian_high_entry,
            "donchian_low_exit": donchian_low_exit,
            "sma_slope": sma_slope,
            "sma_slope_lagged": sma_slope_lagged,
            "sma_slope_diff": sma_slope_diff,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, exit_n, slope_n, slope_lag):
    ind = indicators(df, donchian_n, exit_n, slope_n, slope_lag)
    close = df["close"]

    ruptura_alcista = close > ind["donchian_high_entry"]
    sobre_media = close > ind["sma_slope"]
    pendiente_positiva = ind["sma_slope"] > ind["sma_slope_lagged"]

    entries = (ruptura_alcista & sobre_media & pendiente_positiva).fillna(False)

    ruptura_bajista = close < ind["donchian_low_exit"]
    pierde_media = close < ind["sma_slope"]

    exits = (ruptura_bajista | pierde_media).fillna(False)

    return entries, exits