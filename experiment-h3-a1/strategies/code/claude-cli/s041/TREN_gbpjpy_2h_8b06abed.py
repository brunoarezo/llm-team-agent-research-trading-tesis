import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (10, 60, "int"),
    "n_filtro": (20, 120, "int"),
    "n_salida": (5, 40, "int"),
}


def indicators(df, n_donchian, n_filtro, n_salida):
    close = df["close"]

    donchian_high = close.rolling(n_donchian).max()
    donchian_low = close.rolling(n_salida).min()
    sma_filtro = close.rolling(n_filtro).mean()
    sma_filtro_prev = sma_filtro.shift(n_filtro)
    pendiente = sma_filtro - sma_filtro_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_filtro"] = sma_filtro
    out["sma_filtro_prev"] = sma_filtro_prev
    out["pendiente"] = pendiente
    return out


def generate_signals(df, n_donchian, n_filtro, n_salida):
    close = df["close"]
    ind = indicators(df, n_donchian, n_filtro, n_salida)

    donchian_high_prev = ind["donchian_high"].shift(1)
    donchian_low_prev = ind["donchian_low"].shift(1)
    pendiente_prev = ind["pendiente"].shift(1)

    entries = (close > donchian_high_prev) & (pendiente_prev > 0)
    exits = (close < donchian_low_prev) | (pendiente_prev < 0)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits