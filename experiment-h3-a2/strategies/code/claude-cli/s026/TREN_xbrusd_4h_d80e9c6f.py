import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (40, 80, "int"),
    "n_salida": (10, 35, "int"),
    "n_filtro": (30, 120, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro):
    close = df["close"]

    canal_superior = close.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()
    canal_inferior = close.shift(1).rolling(window=n_salida, min_periods=n_salida).min()
    media_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["canal_superior"] = canal_superior
    out["canal_inferior"] = canal_inferior
    out["media_filtro"] = media_filtro
    return out


def generate_signals(df, n_entrada, n_salida, n_filtro):
    ind = indicators(df, n_entrada, n_salida, n_filtro)

    entries = (ind["close"] > ind["canal_superior"]) & (ind["close"] > ind["media_filtro"])
    exits = ind["close"] < ind["canal_inferior"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits