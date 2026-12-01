import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_don": (10, 60, "int"),
    "n_sal": (5, 40, "int"),
    "n_fast": (5, 40, "int"),
    "n_slow": (30, 150, "int"),
}


def indicators(df, n_don, n_sal, n_fast, n_slow):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_alto = high.rolling(n_don).max().shift(1)
    canal_bajo = low.rolling(n_sal).min().shift(1)

    ma_fast = close.rolling(n_fast).mean()
    ma_slow = close.rolling(n_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo"] = canal_bajo
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["pendiente"] = ma_fast - ma_slow
    return out


def generate_signals(df, n_don, n_sal, n_fast, n_slow):
    ind = indicators(df, n_don, n_sal, n_fast, n_slow)
    close = df["close"]

    ruptura_alcista = close >= ind["canal_alto"]
    tendencia_alcista = ind["ma_fast"] > ind["ma_slow"]

    entries = (ruptura_alcista & tendencia_alcista).fillna(False)

    ruptura_bajista = close < ind["canal_bajo"]
    cruce_bajista = ind["ma_fast"] < ind["ma_slow"]

    exits = (ruptura_bajista | cruce_bajista).fillna(False)

    return entries, exits