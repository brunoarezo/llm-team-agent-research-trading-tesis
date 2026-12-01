import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (80, 220, "int"),
    "n_salida": (20, 70, "int"),
    "n_rapida": (15, 50, "int"),
    "n_lenta": (100, 220, "int"),
}


def indicators(df, n_entrada, n_salida, n_rapida, n_lenta):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_alto_entrada = high.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()
    canal_bajo_salida = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    sma_rapida = close.rolling(window=n_rapida, min_periods=n_rapida).mean()
    sma_lenta = close.rolling(window=n_lenta, min_periods=n_lenta).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["canal_bajo_salida"] = canal_bajo_salida
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["tendencia_alcista"] = sma_rapida > sma_lenta
    return out


def generate_signals(df, n_entrada, n_salida, n_rapida, n_lenta):
    ind = indicators(df, n_entrada, n_salida, n_rapida, n_lenta)
    close = df["close"]

    ruptura_alcista = close > ind["canal_alto_entrada"]
    entradas = ruptura_alcista & ind["tendencia_alcista"]
    entradas = entradas.fillna(False)

    ruptura_bajista = close < ind["canal_bajo_salida"]
    caida_bajo_lenta = close < ind["sma_lenta"]
    salidas = (ruptura_bajista | caida_bajo_lenta).fillna(False)

    return entradas, salidas