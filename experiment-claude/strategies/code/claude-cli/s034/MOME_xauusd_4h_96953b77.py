import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (100, 300, "int"),
    "n_largo": (400, 900, "int"),
    "n_stop": (30, 150, "int"),
}


def indicators(df, n_corto, n_largo, n_stop):
    close = df["close"]

    roc_corto = close / close.shift(n_corto) - 1.0
    roc_largo = close / close.shift(n_largo) - 1.0
    sma_stop = close.rolling(n_stop).mean()

    return pd.DataFrame({
        "roc_corto": roc_corto,
        "roc_largo": roc_largo,
        "sma_stop": sma_stop,
    })


def generate_signals(df, n_corto, n_largo, n_stop):
    close = df["close"]

    roc_corto = close / close.shift(n_corto) - 1.0
    roc_largo = close / close.shift(n_largo) - 1.0
    sma_stop = close.rolling(n_stop).mean()

    cond_corto = roc_corto > 0.0
    cond_largo = roc_largo > 0.0

    estado_entrada = cond_corto & cond_largo
    estado_entrada_prev = estado_entrada.shift(1).fillna(False)

    entries = estado_entrada & (~estado_entrada_prev)

    exits = (~cond_corto) | (close < sma_stop)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits