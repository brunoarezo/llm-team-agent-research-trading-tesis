import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 60, "int"),
    "n_salida": (5, 40, "int"),
    "n_filtro": (20, 150, "int"),
    "n_pendiente": (5, 40, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro, n_pendiente):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(n_entrada).max().shift(1)
    donchian_low = low.rolling(n_salida).min().shift(1)

    sma_filtro = close.rolling(n_filtro).mean()
    sma_pasada = sma_filtro.shift(n_pendiente)
    pendiente = sma_filtro - sma_pasada

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_filtro"] = sma_filtro
    out["sma_pasada"] = sma_pasada
    out["pendiente"] = pendiente
    return out


def generate_signals(df, n_entrada, n_salida, n_filtro, n_pendiente):
    close = df["close"]
    ind = indicators(df, n_entrada, n_salida, n_filtro, n_pendiente)

    ruptura_alcista = close > ind["donchian_high"]
    sobre_media = close > ind["sma_filtro"]
    tendencia_alcista = ind["pendiente"] > 0

    entries = ruptura_alcista & sobre_media & tendencia_alcista
    entries = entries.fillna(False)

    ruptura_bajista = close < ind["donchian_low"]
    pierde_media = close < ind["sma_filtro"]

    exits = ruptura_bajista | pierde_media
    exits = exits.fillna(False)

    return entries, exits