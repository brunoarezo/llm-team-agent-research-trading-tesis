import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_in": (10, 40, "int"),
    "donchian_out": (5, 25, "int"),
    "sma_largo": (50, 300, "int"),
    "slope_n": (5, 40, "int"),
}


def indicators(df, donchian_in, donchian_out, sma_largo, slope_n):
    # Canal de Donchian de entrada: máximo de 'high' de las 'donchian_in'
    # barras ANTERIORES a la actual (shift(1) antes del rolling evita
    # incluir la barra en curso).
    highest_in = df["high"].shift(1).rolling(donchian_in).max()

    # Canal de Donchian de salida (más corto): mínimo de 'low' de las
    # 'donchian_out' barras anteriores.
    lowest_out = df["low"].shift(1).rolling(donchian_out).min()

    # Media larga y su pendiente medida sobre slope_n barras atrás
    # (usa solo información hasta la barra actual).
    sma_long = df["close"].rolling(sma_largo).mean()
    sma_slope = sma_long - sma_long.shift(slope_n)

    return pd.DataFrame(
        {
            "highest_in": highest_in,
            "lowest_out": lowest_out,
            "sma_long": sma_long,
            "sma_slope": sma_slope,
        },
        index=df.index,
    )


def generate_signals(df, donchian_in, donchian_out, sma_largo, slope_n):
    ind = indicators(df, donchian_in, donchian_out, sma_largo, slope_n)

    entries = (df["close"] > ind["highest_in"]) & (ind["sma_slope"] > 0)
    exits = (df["close"] < ind["lowest_out"]) | (df["close"] < ind["sma_long"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits