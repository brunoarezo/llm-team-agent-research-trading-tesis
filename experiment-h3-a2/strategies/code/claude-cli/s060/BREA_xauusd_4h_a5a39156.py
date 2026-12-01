import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 120, "int"),
    "n_salida": (5, 60, "int"),
}

def indicators(df, n_entrada, n_salida):
    canal_alto_entrada = df["high"].rolling(window=n_entrada).max().shift(1)
    canal_bajo_salida = df["low"].rolling(window=n_salida).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["canal_bajo_salida"] = canal_bajo_salida
    return out

def generate_signals(df, n_entrada, n_salida):
    ind = indicators(df, n_entrada, n_salida)

    entradas = df["close"] > ind["canal_alto_entrada"]
    salidas = df["close"] < ind["canal_bajo_salida"]

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas