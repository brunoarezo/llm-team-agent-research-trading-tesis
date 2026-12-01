import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 60, "int"),
    "n_salida": (5, 30, "int"),
    "n_filtro": (10, 60, "int"),
    "slope_lb": (3, 20, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro, slope_lb):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(n_entrada).max().shift(1)
    donchian_low = low.rolling(n_salida).min().shift(1)

    sma_filtro = close.rolling(n_filtro).mean()
    sma_filtro_lag = sma_filtro.shift(slope_lb)
    slope = sma_filtro - sma_filtro_lag

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_filtro"] = sma_filtro
    out["sma_filtro_lag"] = sma_filtro_lag
    out["slope"] = slope
    return out


def generate_signals(df, n_entrada, n_salida, n_filtro, slope_lb):
    ind = indicators(df, n_entrada, n_salida, n_filtro, slope_lb)
    close = df["close"]

    pendiente_positiva = ind["slope"] > 0

    entries = (close > ind["donchian_high"]) & pendiente_positiva
    exits = (close < ind["donchian_low"]) | (~pendiente_positiva)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits