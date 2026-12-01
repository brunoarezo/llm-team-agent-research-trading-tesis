import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 50, "int"),
    "n_salida": (5, 30, "int"),
    "n_lento": (20, 100, "int"),
    "n_pendiente": (5, 30, "int"),
}


def indicators(df, n_canal, n_salida, n_lento, n_pendiente):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de ruptura: máximo/mínimo de las n_canal / n_salida barras
    # anteriores a la actual (shift(1) excluye la barra en curso).
    canal_superior = high.rolling(n_canal).max().shift(1)
    canal_inferior = low.rolling(n_salida).min().shift(1)

    # Media móvil lenta y su valor n_pendiente barras atrás, para medir
    # la dirección de la tendencia de fondo.
    ma_lenta = close.rolling(n_lento).mean()
    ma_lenta_ref = ma_lenta.shift(n_pendiente)
    pendiente = ma_lenta - ma_lenta_ref

    out = pd.DataFrame(
        {
            "canal_superior": canal_superior,
            "canal_inferior": canal_inferior,
            "ma_lenta": ma_lenta,
            "ma_lenta_ref": ma_lenta_ref,
            "pendiente": pendiente,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_canal, n_salida, n_lento, n_pendiente):
    ind = indicators(df, n_canal, n_salida, n_lento, n_pendiente)
    close = df["close"]

    entries = (close > ind["canal_superior"]) & (ind["pendiente"] > 0)
    exits = (close < ind["canal_inferior"]) | (ind["pendiente"] < 0)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits