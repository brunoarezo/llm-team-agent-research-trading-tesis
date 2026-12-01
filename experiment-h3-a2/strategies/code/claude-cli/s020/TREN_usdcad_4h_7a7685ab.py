import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (20, 80, "int"),
    "n_salida": (5, 40, "int"),
}


def indicators(df, n_rapida, n_lenta, n_salida):
    sma_rapida = df["close"].rolling(window=n_rapida, min_periods=n_rapida).mean()
    sma_lenta = df["close"].rolling(window=n_lenta, min_periods=n_lenta).mean()
    sma_salida = df["close"].rolling(window=n_salida, min_periods=n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["sma_salida"] = sma_salida
    out["diff_cruce"] = sma_rapida - sma_lenta
    out["diff_tendencia"] = df["close"] - sma_lenta
    out["diff_salida"] = df["close"] - sma_salida
    return out


def generate_signals(df, n_rapida, n_lenta, n_salida):
    ind = indicators(df, n_rapida, n_lenta, n_salida)

    diff_cruce = ind["diff_cruce"]
    diff_cruce_prev = diff_cruce.shift(1)

    cruce_alcista = (diff_cruce_prev <= 0) & (diff_cruce > 0)
    por_encima_lenta = df["close"] > ind["sma_lenta"]

    entries = cruce_alcista & por_encima_lenta
    entries = entries.fillna(False)

    exits = df["close"] < ind["sma_salida"]
    exits = exits.fillna(False)

    return entries, exits