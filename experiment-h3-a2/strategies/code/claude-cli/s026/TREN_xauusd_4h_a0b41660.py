import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (30, 100, "int"),
    "n_filtro": (30, 150, "int"),
    "n_salida": (5, 40, "int"),
}


def indicators(df, n_canal, n_filtro, n_salida):
    canal_max = df["close"].rolling(n_canal).max().shift(1)
    canal_min_salida = df["close"].rolling(n_salida).min().shift(1)
    media_filtro = df["close"].rolling(n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["media_filtro"] = media_filtro
    out["dist_ruptura"] = df["close"] - canal_max
    out["dist_filtro"] = df["close"] - media_filtro
    return out


def generate_signals(df, n_canal, n_filtro, n_salida):
    ind = indicators(df, n_canal, n_filtro, n_salida)

    entries = (df["close"] > ind["canal_max"]) & (df["close"] > ind["media_filtro"])
    exits = (df["close"] < ind["canal_min_salida"]) | (df["close"] < ind["media_filtro"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits