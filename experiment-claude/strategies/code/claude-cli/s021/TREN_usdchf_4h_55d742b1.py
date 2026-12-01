import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 100, "int"),
    "n_salida": (5, 40, "int"),
}


def indicators(df, n_entrada, n_salida):
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)

    canal_alto = prev_high.rolling(window=n_entrada, min_periods=n_entrada).max()
    canal_bajo = prev_low.rolling(window=n_salida, min_periods=n_salida).min()

    return pd.DataFrame({
        "canal_alto_entrada": canal_alto,
        "canal_bajo_salida": canal_bajo,
    }, index=df.index)


def generate_signals(df, n_entrada, n_salida):
    ind = indicators(df, n_entrada, n_salida)

    entries = df["close"] > ind["canal_alto_entrada"]
    exits = df["close"] < ind["canal_bajo_salida"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits