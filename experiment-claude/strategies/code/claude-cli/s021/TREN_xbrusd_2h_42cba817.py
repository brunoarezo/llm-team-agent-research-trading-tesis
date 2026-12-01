import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 100, "int"),
    "n_salida": (5, 50, "int"),
    "n_filtro": (10, 100, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal Donchian de entrada: máximo de las n_entrada barras previas,
    # excluyendo la barra actual (shift(1) antes del rolling).
    donchian_high_entry = (
        high.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()
    )

    # Canal Donchian de salida (más corto): mínimo de las n_salida barras
    # previas, también excluyendo la barra actual.
    donchian_low_exit = (
        low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()
    )

    # Media móvil de cierre como filtro de deriva de fondo.
    sma_filter = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    return pd.DataFrame(
        {
            "donchian_high_entry": donchian_high_entry,
            "donchian_low_exit": donchian_low_exit,
            "sma_filter": sma_filter,
        },
        index=df.index,
    )


def generate_signals(df, n_entrada, n_salida, n_filtro):
    ind = indicators(df, n_entrada, n_salida, n_filtro)
    close = df["close"]

    entries = (close > ind["donchian_high_entry"]) & (close > ind["sma_filter"])
    exits = (close < ind["donchian_low_exit"]) | (close < ind["sma_filter"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits