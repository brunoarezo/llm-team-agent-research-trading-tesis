import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 120, "int"),
    "n_salida": (5, 80, "int"),
    "atr_periodo": (10, 40, "int"),
    "atr_media_periodo": (50, 200, "int"),
}


def indicators(df, n_entrada, n_salida, atr_periodo, atr_media_periodo):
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
    atr_media = atr.rolling(atr_media_periodo).mean()

    canal_max_entrada = high.rolling(n_entrada).max().shift(1)
    canal_min_salida = low.rolling(n_salida).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_media"] = atr_media
    out["canal_max_entrada"] = canal_max_entrada
    out["canal_min_salida"] = canal_min_salida
    return out


def generate_signals(df, n_entrada, n_salida, atr_periodo, atr_media_periodo):
    ind = indicators(df, n_entrada, n_salida, atr_periodo, atr_media_periodo)
    close = df["close"]

    volatilidad_ok = ind["atr"] > ind["atr_media"]
    ruptura_alcista = close > ind["canal_max_entrada"]

    entries = (ruptura_alcista & volatilidad_ok).fillna(False)

    ruptura_bajista = close < ind["canal_min_salida"]
    exits = ruptura_bajista.fillna(False)

    return entries, exits