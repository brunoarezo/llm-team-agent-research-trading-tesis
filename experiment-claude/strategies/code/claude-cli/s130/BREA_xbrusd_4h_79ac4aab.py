import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_alto": (10, 60, "int"),
    "n_bajo": (5, 40, "int"),
    "n_tendencia": (20, 150, "int"),
}


def indicators(df, n_alto, n_bajo, n_tendencia):
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)

    canal_alto = high_prev.rolling(window=n_alto, min_periods=n_alto).max()
    canal_bajo = low_prev.rolling(window=n_bajo, min_periods=n_bajo).min()
    media_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo"] = canal_bajo
    out["media_tendencia"] = media_tendencia
    out["dist_ruptura"] = df["close"] - canal_alto
    out["dist_tendencia"] = df["close"] - media_tendencia
    return out


def generate_signals(df, n_alto, n_bajo, n_tendencia):
    ind = indicators(df, n_alto, n_bajo, n_tendencia)

    ruptura_alcista = df["close"] > ind["canal_alto"]
    sobre_tendencia = df["close"] > ind["media_tendencia"]

    entries = (ruptura_alcista & sobre_tendencia).fillna(False)

    ruptura_bajista = df["close"] < ind["canal_bajo"]
    pierde_tendencia = df["close"] < ind["media_tendencia"]

    exits = (ruptura_bajista | pierde_tendencia).fillna(False)

    return entries, exits