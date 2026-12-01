import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_entrada": (15, 120, "int"),
    "ratio_salida": (2.0, 6.0, "float"),
}


def indicators(df, n_entrada, ratio_salida):
    n_entrada = int(round(n_entrada))
    m = max(3, int(round(n_entrada / ratio_salida)))

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de entrada: maximo de los high de las n_entrada barras previas, excluyendo la actual
    canal_entrada = high.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()

    # Canal de salida: minimo de los low de las m barras previas, excluyendo la actual
    canal_salida = low.shift(1).rolling(window=m, min_periods=m).min()

    out = pd.DataFrame(index=df.index)
    out["canal_entrada"] = canal_entrada
    out["canal_salida"] = canal_salida
    out["close"] = close
    out["m_efectivo"] = float(m)
    return out


def generate_signals(df, n_entrada, ratio_salida):
    ind = indicators(df, n_entrada, ratio_salida)

    canal_entrada = ind["canal_entrada"]
    canal_salida = ind["canal_salida"]
    close = df["close"]

    entries_raw = close > canal_entrada
    exits_raw = close < canal_salida

    entries_raw = entries_raw.fillna(False)
    exits_raw = exits_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position = False
    for i in range(n):
        if not position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                position = True
        else:
            if exits_raw.iloc[i]:
                exits.iloc[i] = True
                position = False

    return entries, exits