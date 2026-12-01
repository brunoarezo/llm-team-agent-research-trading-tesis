import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (40, 130, "int"),
    "n_salida": (10, 60, "int"),
}

def indicators(df, n_entrada, n_salida):
    canal_alto = df["high"].rolling(n_entrada).max().shift(1)
    canal_bajo = df["low"].rolling(n_salida).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo"] = canal_bajo
    return out

def generate_signals(df, n_entrada, n_salida):
    ind = indicators(df, n_entrada, n_salida)

    entradas = df["close"] > ind["canal_alto"]
    salidas = df["close"] < ind["canal_bajo"]

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas