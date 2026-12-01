import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 80, "int"),
    "n_salida": (10, 50, "int"),
    "atr_periodo": (10, 40, "int"),
    "atr_mediana_periodo": (50, 200, "int"),
}


def indicators(df, n_entrada, n_salida, atr_periodo, atr_mediana_periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_periodo).mean()
    atr_mediana = atr.rolling(atr_mediana_periodo).median()

    canal_alto = close.shift(1).rolling(n_entrada).max()
    canal_bajo = close.shift(1).rolling(n_salida).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["canal_alto"] = canal_alto
    out["canal_bajo"] = canal_bajo
    return out


def generate_signals(df, n_entrada, n_salida, atr_periodo, atr_mediana_periodo):
    ind = indicators(df, n_entrada, n_salida, atr_periodo, atr_mediana_periodo)
    close = df["close"]

    expansion = ind["atr"] > ind["atr_mediana"]
    ruptura_alta = close > ind["canal_alto"]
    ruptura_baja = close < ind["canal_bajo"]

    entries = (ruptura_alta & expansion).fillna(False)
    exits = ruptura_baja.fillna(False)

    return entries, exits