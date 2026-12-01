import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rapida": (5, 25, "int"),
    "ventana_lenta": (20, 80, "int"),
    "n_trailing": (3, 30, "int"),
}


def indicators(df, ventana_rapida, ventana_lenta, n_trailing):
    ema_rapida = df["close"].ewm(span=ventana_rapida, adjust=False).mean()
    ema_lenta = df["close"].ewm(span=ventana_lenta, adjust=False).mean()

    close_pasado = df["close"].shift(ventana_lenta)
    momentum = df["close"] - close_pasado

    minimo_trailing = df["low"].shift(1).rolling(window=n_trailing).min()

    out = pd.DataFrame(index=df.index)
    out["ema_rapida"] = ema_rapida
    out["ema_lenta"] = ema_lenta
    out["diff_emas"] = ema_rapida - ema_lenta
    out["momentum"] = momentum
    out["minimo_trailing"] = minimo_trailing
    return out


def generate_signals(df, ventana_rapida, ventana_lenta, n_trailing):
    ind = indicators(df, ventana_rapida, ventana_lenta, n_trailing)

    cruce_arriba = (ind["diff_emas"] > 0) & (ind["diff_emas"].shift(1) <= 0)
    cruce_abajo = (ind["diff_emas"] < 0) & (ind["diff_emas"].shift(1) >= 0)

    momentum_positivo = ind["momentum"] > 0

    entradas = cruce_arriba & momentum_positivo

    salida_trailing = df["close"] < ind["minimo_trailing"]
    salidas = salida_trailing | cruce_abajo

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas