import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (20, 80, "int"),
    "n_largo": (50, 250, "int"),
    "n_atr": (7, 30, "int"),
    "n_salida": (5, 40, "int"),
}


def indicators(df, n_canal, n_largo, n_atr, n_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_max = high.shift(1).rolling(n_canal).max()
    canal_min_salida = low.shift(1).rolling(n_salida).min()
    media_larga = close.rolling(n_largo).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()
    atr_mediana = atr.rolling(n_largo).median()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["media_larga"] = media_larga
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    return out


def generate_signals(df, n_canal, n_largo, n_atr, n_salida):
    ind = indicators(df, n_canal, n_largo, n_atr, n_salida)
    close = df["close"]

    ruptura_alcista = close > ind["canal_max"]
    tendencia_larga = close > ind["media_larga"]
    recorrido_suficiente = ind["atr"] > ind["atr_mediana"]

    entries = ruptura_alcista & tendencia_larga & recorrido_suficiente
    entries = entries.fillna(False)

    ruptura_bajista = close < ind["canal_min_salida"]
    perdida_tendencia = close < ind["media_larga"]

    exits = ruptura_bajista | perdida_tendencia
    exits = exits.fillna(False)

    return entries, exits