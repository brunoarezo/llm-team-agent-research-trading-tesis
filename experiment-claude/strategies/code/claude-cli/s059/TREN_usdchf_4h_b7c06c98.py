import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 80, "int"),
    "n_salida": (10, 50, "int"),
    "n_filtro": (30, 150, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_alto_entrada = high.rolling(n_entrada).max().shift(1)
    canal_bajo_salida = low.rolling(n_salida).min().shift(1)
    media_filtro = close.rolling(n_filtro).mean()

    return pd.DataFrame(
        {
            "canal_alto_entrada": canal_alto_entrada,
            "canal_bajo_salida": canal_bajo_salida,
            "media_filtro": media_filtro,
        },
        index=df.index,
    )


def generate_signals(df, n_entrada, n_salida, n_filtro):
    ind = indicators(df, n_entrada, n_salida, n_filtro)
    close = df["close"]

    entries = (close > ind["canal_alto_entrada"]) & (close > ind["media_filtro"])
    exits = close < ind["canal_bajo_salida"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits