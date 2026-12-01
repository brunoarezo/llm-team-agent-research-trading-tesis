import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "sma_largo": (50, 300, "int"),
    "pendiente_n": (5, 60, "int"),
    "salida_n": (5, 40, "int"),
}


def indicators(df, donchian_n, sma_largo, pendiente_n, salida_n):
    close = df["close"]

    # Canal Donchian de entrada: máximo de las últimas donchian_n barras
    # CERRADAS previas a la actual (shift(1) excluye la barra en curso).
    donchian_upper = close.rolling(donchian_n).max().shift(1)

    # Canal de salida: mínimo de las últimas salida_n barras cerradas previas.
    donchian_lower_exit = close.rolling(salida_n).min().shift(1)

    # Media larga y su valor pendiente_n barras atrás, para medir pendiente.
    sma_largo_s = close.rolling(sma_largo).mean()
    sma_largo_prev = sma_largo_s.shift(pendiente_n)
    sma_slope = sma_largo_s - sma_largo_prev

    out = pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "donchian_lower_exit": donchian_lower_exit,
            "sma_largo": sma_largo_s,
            "sma_largo_prev": sma_largo_prev,
            "sma_slope": sma_slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, sma_largo, pendiente_n, salida_n):
    ind = indicators(df, donchian_n, sma_largo, pendiente_n, salida_n)
    close = df["close"]

    slope_positive = ind["sma_slope"] > 0

    # Entrada: ruptura del canal de Donchian hacia arriba con la media
    # larga en pendiente positiva (carry acumulándose a favor del cruce).
    breakout_up = close > ind["donchian_upper"]
    entries = breakout_up & slope_positive

    # Salida: ruptura del canal inferior o pérdida de la pendiente positiva
    # de la media larga (se corta el argumento de carry en curso).
    breakout_down = close < ind["donchian_lower_exit"]
    slope_lost = ~slope_positive
    exits = breakout_down | slope_lost

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits