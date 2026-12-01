import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 100, "int"),
    "n_filtro": (20, 100, "int"),
    "n_salida": (5, 40, "int"),
}


def indicators(df, n_entrada, n_filtro, n_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal Donchian de ruptura (largo): máximo de las n_entrada barras
    # previas, excluyendo la barra en curso mediante shift(1).
    donchian_upper = high.rolling(window=n_entrada, min_periods=n_entrada).max().shift(1)

    # Media móvil simple de filtro de tendencia, calculada solo sobre
    # barras ya cerradas (shift(1) evita incluir el cierre actual).
    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean().shift(1)

    # Canal Donchian de seguimiento (corto) para la salida: mínimo de las
    # n_salida barras previas, también excluyendo la barra en curso.
    donchian_lower = low.rolling(window=n_salida, min_periods=n_salida).min().shift(1)

    out = pd.DataFrame(
        {
            "close": close,
            "donchian_upper": donchian_upper,
            "sma_filtro": sma_filtro,
            "donchian_lower": donchian_lower,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entrada, n_filtro, n_salida):
    ind = indicators(df, n_entrada, n_filtro, n_salida)

    ruptura_alcista = ind["close"] > ind["donchian_upper"]
    por_encima_de_tendencia = ind["close"] > ind["sma_filtro"]

    entries = (ruptura_alcista & por_encima_de_tendencia).fillna(False)

    exits = (ind["close"] < ind["donchian_lower"]).fillna(False)

    return entries, exits