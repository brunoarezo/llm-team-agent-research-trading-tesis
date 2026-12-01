import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_pendiente": (5, 40, "int"),
    "n_salida": (5, 30, "int"),
}


def indicators(df, n_canal, n_pendiente, n_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal Donchian de entrada: máximo de las n_canal barras cerradas previas
    # (excluye la barra actual mediante shift(1)).
    canal_superior = high.rolling(window=n_canal, min_periods=n_canal).max().shift(1)

    # Canal Donchian de salida (más corto, canal opuesto): mínimo de las
    # n_salida barras cerradas previas.
    canal_inferior = low.rolling(window=n_salida, min_periods=n_salida).min().shift(1)

    # Media móvil y su pendiente, medida como diferencia frente a n_pendiente
    # barras atrás. Ambas usan solo información hasta la barra actual (ya
    # cerrada), sin adelantar datos.
    ma = close.rolling(window=n_pendiente, min_periods=n_pendiente).mean()
    ma_pendiente = ma - ma.shift(n_pendiente)

    out = pd.DataFrame(index=df.index)
    out["canal_superior"] = canal_superior
    out["canal_inferior"] = canal_inferior
    out["ma"] = ma
    out["ma_pendiente"] = ma_pendiente

    return out


def generate_signals(df, n_canal, n_pendiente, n_salida):
    ind = indicators(df, n_canal, n_pendiente, n_salida)
    close = df["close"]

    ruptura_alcista = close > ind["canal_superior"]
    pendiente_positiva = ind["ma_pendiente"] > 0

    entries = (ruptura_alcista & pendiente_positiva).fillna(False)

    ruptura_bajista = close < ind["canal_inferior"]
    exits = ruptura_bajista.fillna(False)

    return entries, exits