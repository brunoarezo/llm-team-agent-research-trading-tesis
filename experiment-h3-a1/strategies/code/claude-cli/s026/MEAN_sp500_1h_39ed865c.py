import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (100, 300, "int"),
    "n_corto": (5, 30, "int"),
}


def indicators(df, n_largo, n_corto):
    sma_largo = df["close"].rolling(n_largo).mean()
    sma_corto = df["close"].rolling(n_corto).mean()
    max_corto = df["close"].rolling(n_corto).max()

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["max_corto"] = max_corto
    out["close"] = df["close"]
    return out


def generate_signals(df, n_largo, n_corto):
    ind = indicators(df, n_largo, n_corto)

    close = df["close"]
    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]
    max_corto_prev = ind["max_corto"].shift(1)

    tendencia_alcista = close > sma_largo
    debajo_corto = close < sma_corto
    encima_corto_prev = close.shift(1) > sma_corto.shift(1)

    entries = tendencia_alcista & debajo_corto & encima_corto_prev
    entries = entries.fillna(False)

    recupera_maximo = close > max_corto_prev
    invalida_tendencia = close < sma_largo

    exits = recupera_maximo | invalida_tendencia
    exits = exits.fillna(False)

    return entries, exits