import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (60, 250, "int"),
    "n_salida": (20, 100, "int"),
}


def indicators(df, n_entrada, n_salida):
    close = df["close"]

    # Canal de Donchian de cierres para la entrada: máximo de los últimos
    # n_entrada cierres, SIN incluir la barra actual (shift(1) antes del
    # rolling) para no usar información futura.
    canal_entrada_max = close.shift(1).rolling(
        window=n_entrada, min_periods=n_entrada
    ).max()

    # Canal de Donchian de cierres para la salida: mínimo de los últimos
    # n_salida cierres, tampoco incluye la barra actual.
    canal_salida_min = close.shift(1).rolling(
        window=n_salida, min_periods=n_salida
    ).min()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["canal_entrada_max"] = canal_entrada_max
    out["canal_salida_min"] = canal_salida_min
    return out


def generate_signals(df, n_entrada, n_salida):
    ind = indicators(df, n_entrada, n_salida)

    entries = ind["close"] > ind["canal_entrada_max"]
    exits = ind["close"] < ind["canal_salida_min"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits