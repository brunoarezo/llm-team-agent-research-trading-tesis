import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (50, 250, "int"),
    "n_salida": (10, 150, "int"),
}


def indicators(df, n_entrada, n_salida):
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)

    canal_superior = high_prev.rolling(window=n_entrada, min_periods=n_entrada).max()
    canal_inferior = low_prev.rolling(window=n_salida, min_periods=n_salida).min()

    out = pd.DataFrame(index=df.index)
    out["canal_superior"] = canal_superior
    out["canal_inferior"] = canal_inferior
    return out


def generate_signals(df, n_entrada, n_salida):
    ind = indicators(df, n_entrada, n_salida)

    entries = df["close"] > ind["canal_superior"]
    exits = df["close"] < ind["canal_inferior"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits