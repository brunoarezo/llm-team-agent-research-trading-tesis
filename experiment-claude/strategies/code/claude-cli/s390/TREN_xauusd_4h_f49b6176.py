import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_lenta": (20, 100, "int"),
    "ventana_rapida": (5, 30, "int"),
    "salida_barras": (5, 40, "int"),
}


def indicators(df, ventana_lenta, ventana_rapida, salida_barras):
    close = df["close"]

    sma_lenta = close.rolling(window=ventana_lenta, min_periods=ventana_lenta).mean()
    sma_lenta_prev = sma_lenta.shift(ventana_rapida)

    max_rapida_prev = close.shift(1).rolling(
        window=ventana_rapida, min_periods=ventana_rapida
    ).max()

    min_salida_prev = df["low"].shift(1).rolling(
        window=salida_barras, min_periods=salida_barras
    ).min()

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_lenta_prev"] = sma_lenta_prev
    out["max_rapida_prev"] = max_rapida_prev
    out["min_salida_prev"] = min_salida_prev
    out["close"] = close

    return out


def generate_signals(df, ventana_lenta, ventana_rapida, salida_barras):
    ind = indicators(df, ventana_lenta, ventana_rapida, salida_barras)
    close = df["close"]

    sma_creciente = ind["sma_lenta"] > ind["sma_lenta_prev"]

    entries = (
        (close > ind["sma_lenta"])
        & (close > ind["max_rapida_prev"])
        & sma_creciente
    )

    exits = (close < ind["min_salida_prev"]) | (close < ind["sma_lenta"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits