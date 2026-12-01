import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 60, "int"),
    "n_salida": (5, 40, "int"),
    "n_filtro": (30, 150, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro):
    high_prev_max = df["high"].shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()
    low_prev_min = df["low"].shift(1).rolling(window=n_salida, min_periods=n_salida).min()
    sma_filtro = df["close"].rolling(window=n_filtro, min_periods=n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["high_prev_max"] = high_prev_max
    out["low_prev_min"] = low_prev_min
    out["sma_filtro"] = sma_filtro
    out["close"] = df["close"]
    return out


def generate_signals(df, n_entrada, n_salida, n_filtro):
    ind = indicators(df, n_entrada, n_salida, n_filtro)

    close = ind["close"]
    sma_filtro = ind["sma_filtro"]
    sma_filtro_prev = sma_filtro.shift(1)
    close_prev = close.shift(1)

    entries = (close > ind["high_prev_max"]) & (close > sma_filtro)

    salida_canal = close < ind["low_prev_min"]
    cruce_bajista_media = (close < sma_filtro) & (close_prev >= sma_filtro_prev)
    exits = salida_canal | cruce_bajista_media

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits