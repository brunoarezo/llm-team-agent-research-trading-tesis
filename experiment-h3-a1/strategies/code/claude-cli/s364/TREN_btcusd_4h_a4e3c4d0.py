import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "slope_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, donchian_n, slope_n, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian superior: máximo de las donchian_n barras PREVIAS,
    # excluyendo la propia barra de señal (shift(1) sobre el rolling max).
    donchian_upper = high.rolling(donchian_n, min_periods=donchian_n).max().shift(1)

    # Canal de Donchian inferior (trailing stop): mínimo de las exit_n barras
    # previas, excluyendo la propia barra.
    donchian_lower = low.rolling(exit_n, min_periods=exit_n).min().shift(1)

    # Media móvil simple y su valor slope_n barras atrás (pendiente).
    sma = close.rolling(slope_n, min_periods=slope_n).mean()
    sma_lag = sma.shift(slope_n)
    sma_slope = sma - sma_lag

    out = pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "donchian_lower": donchian_lower,
            "sma": sma,
            "sma_lag": sma_lag,
            "sma_slope": sma_slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, slope_n, exit_n):
    close = df["close"]
    ind = indicators(df, donchian_n, slope_n, exit_n)

    donchian_upper = ind["donchian_upper"]
    donchian_lower = ind["donchian_lower"]
    sma = ind["sma"]
    sma_slope = ind["sma_slope"]

    # Condición evaluada sobre la barra ya cerrada (close actual = "barra
    # anterior" respecto de la barra en la que se ejecuta la orden):
    # ruptura de máximos previos + filtro de tendencia por pendiente positiva.
    breakout_cond = (
        (close > donchian_upper)
        & (close > sma)
        & (sma_slope > 0)
    )

    # Se desplaza un paso para ejecutar en la apertura de la barra siguiente.
    entries = breakout_cond.shift(1).fillna(False).astype(bool)

    # Salida: trailing de canal inferior o pérdida de la media, evaluado
    # también sobre la barra cerrada y ejecutado en la apertura siguiente.
    exit_cond = (close < donchian_lower) | (close < sma)
    exits = exit_cond.shift(1).fillna(False).astype(bool)

    return entries, exits