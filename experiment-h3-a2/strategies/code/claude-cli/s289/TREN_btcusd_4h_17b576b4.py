import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapido": (5, 30, "int"),
    "n_lento": (25, 80, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (2.0, 6.0, "float"),
}


def indicators(df, n_rapido, n_lento, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida = close.rolling(n_rapido).mean()
    sma_lenta = close.rolling(n_lento).mean()
    sma_lenta_prev = sma_lenta.shift(n_rapido)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Máximo del close desde la entrada más reciente (sin usar futuro):
    # se calcula de forma expansiva reiniciada en cada nueva entrada,
    # pero como eso requiere conocer las entradas primero, aquí se expone
    # el máximo acumulado condicionado a estar por encima de la SMA lenta
    # (aproximación causal de "racha alcista en curso").
    en_tendencia = close > sma_lenta
    grupo = (~en_tendencia).cumsum()
    max_close_racha = close.groupby(grupo).cummax()

    out = pd.DataFrame(
        {
            "sma_rapida": sma_rapida,
            "sma_lenta": sma_lenta,
            "sma_lenta_prev": sma_lenta_prev,
            "atr": atr,
            "max_close_racha": max_close_racha,
            "trailing_stop": max_close_racha - atr_mult * atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rapido, n_lento, atr_n, atr_mult):
    ind = indicators(df, n_rapido, n_lento, atr_n, atr_mult)
    close = df["close"]

    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    sma_lenta_prev = ind["sma_lenta_prev"]
    trailing_stop = ind["trailing_stop"]

    sma_rapida_prev1 = sma_rapida.shift(1)
    sma_lenta_prev1 = sma_lenta.shift(1)

    cruce_alcista = (sma_rapida_prev1 <= sma_lenta_prev1) & (sma_rapida > sma_lenta)
    filtro_pendiente = sma_lenta > sma_lenta_prev
    precio_sobre_lenta = close > sma_lenta

    entries = cruce_alcista & filtro_pendiente & precio_sobre_lenta
    entries = entries.fillna(False)

    cruce_bajista = (sma_rapida_prev1 >= sma_lenta_prev1) & (sma_rapida < sma_lenta)
    salida_stop = close < trailing_stop

    exits = cruce_bajista | salida_stop
    exits = exits.fillna(False)

    return entries, exits