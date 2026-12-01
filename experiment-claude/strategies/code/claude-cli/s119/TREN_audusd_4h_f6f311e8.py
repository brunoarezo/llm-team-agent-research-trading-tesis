import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (10, 35, "int"),
    "n_lenta": (40, 90, "int"),
    "sep_min": (0.0005, 0.01, "float"),
}


def indicators(df, n_rapida, n_lenta, sep_min):
    ema_rapida = df["close"].ewm(span=n_rapida, adjust=False).mean()
    ema_lenta = df["close"].ewm(span=n_lenta, adjust=False).mean()
    separacion_rel = (ema_rapida - ema_lenta) / ema_lenta

    return pd.DataFrame({
        "ema_rapida": ema_rapida,
        "ema_lenta": ema_lenta,
        "separacion_rel": separacion_rel,
        "sep_min": sep_min,
    }, index=df.index)


def generate_signals(df, n_rapida, n_lenta, sep_min):
    ind = indicators(df, n_rapida, n_lenta, sep_min)

    condicion_larga = (ind["ema_rapida"] > ind["ema_lenta"]) & (ind["separacion_rel"] > sep_min)
    condicion_larga = condicion_larga.fillna(False)

    entradas = condicion_larga & (~condicion_larga.shift(1).fillna(False))

    condicion_salida = (ind["ema_rapida"] < ind["ema_lenta"]) | (ind["separacion_rel"] < 0)
    condicion_salida = condicion_salida.fillna(False)

    salidas = condicion_salida & (~condicion_salida.shift(1).fillna(False))

    return entradas, salidas