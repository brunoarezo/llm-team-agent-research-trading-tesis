import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (40, 250, "int"),
    "n_filtro": (100, 400, "int"),
    "n_salida": (10, 100, "int"),
}


def indicators(df, n_entrada, n_filtro, n_salida):
    # Canal de ruptura de entrada: máximo de las n_entrada barras ANTERIORES
    # (rolling incluye la barra actual, así que se desplaza 1 para excluirla).
    donchian_high_entrada = df["high"].rolling(window=n_entrada, min_periods=n_entrada).max().shift(1)

    # Canal de salida, más corto y asimétrico: mínimo de las n_salida barras ANTERIORES.
    donchian_low_salida = df["low"].rolling(window=n_salida, min_periods=n_salida).min().shift(1)

    # Filtro de tendencia de fondo: media móvil simple calculada hasta la barra previa.
    sma_filtro = df["close"].rolling(window=n_filtro, min_periods=n_filtro).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entrada"] = donchian_high_entrada
    out["donchian_low_salida"] = donchian_low_salida
    out["sma_filtro"] = sma_filtro
    out["close"] = df["close"]
    return out


def generate_signals(df, n_entrada, n_filtro, n_salida):
    ind = indicators(df, n_entrada, n_filtro, n_salida)

    close = df["close"]
    donchian_high_entrada = ind["donchian_high_entrada"]
    donchian_low_salida = ind["donchian_low_salida"]
    sma_filtro = ind["sma_filtro"]

    entries = (close > donchian_high_entrada) & (close > sma_filtro)
    exits = (close < donchian_low_salida) | (close < sma_filtro)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits