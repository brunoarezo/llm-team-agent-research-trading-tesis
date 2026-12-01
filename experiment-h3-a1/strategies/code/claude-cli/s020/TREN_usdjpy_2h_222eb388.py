import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (40, 150, "int"),
    "n_salida": (5, 40, "int"),
    "n_filtro": (20, 120, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal Donchian de entrada (largo): máximo de las n_entrada barras
    # ANTERIORES, excluyendo la barra actual (shift(1) sobre el rolling).
    donchian_upper = high.rolling(window=n_entrada, min_periods=n_entrada).max().shift(1)

    # Canal Donchian de salida (corto, asimétrico): mínimo de las n_salida
    # barras anteriores, también excluyendo la barra actual.
    donchian_lower = low.rolling(window=n_salida, min_periods=n_salida).min().shift(1)

    # Media móvil simple como filtro de dirección de fondo.
    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    return pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "donchian_lower": donchian_lower,
            "sma_filtro": sma_filtro,
        },
        index=df.index,
    )


def generate_signals(df, n_entrada, n_salida, n_filtro):
    ind = indicators(df, n_entrada, n_salida, n_filtro)
    close = df["close"]

    donchian_upper = ind["donchian_upper"]
    donchian_lower = ind["donchian_lower"]
    sma_filtro = ind["sma_filtro"]

    entries = (close > donchian_upper) & (close > sma_filtro)
    exits = (close < donchian_lower) | (close < sma_filtro)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits