import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 80, "int"),
    "n_salida": (10, 50, "int"),
    "ma_tendencia": (50, 250, "int"),
}


def indicators(df, n_entrada, n_salida, ma_tendencia):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_superior = high.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()
    canal_inferior = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()
    media_tendencia = close.rolling(window=ma_tendencia, min_periods=ma_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_superior"] = canal_superior
    out["canal_inferior"] = canal_inferior
    out["media_tendencia"] = media_tendencia
    out["close"] = close
    return out


def generate_signals(df, n_entrada, n_salida, ma_tendencia):
    ind = indicators(df, n_entrada, n_salida, ma_tendencia)
    close = df["close"]

    entries = (close > ind["canal_superior"]) & (close > ind["media_tendencia"])
    exits = (close < ind["canal_inferior"]) | (close < ind["media_tendencia"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits