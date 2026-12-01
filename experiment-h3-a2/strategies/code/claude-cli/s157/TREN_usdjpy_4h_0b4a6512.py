import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (10, 60, "int"),
    "ma_lento": (30, 150, "int"),
    "ma_rapido": (5, 30, "int"),
}


def indicators(df, canal_n, ma_lento, ma_rapido):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_n_salida = max(2, canal_n // 2)

    # Canal de entrada: máximo de 'high' de las canal_n barras PREVIAS
    # (rolling incluye la barra actual, por eso se desplaza 1 antes de comparar)
    canal_entrada_high = high.rolling(canal_n, min_periods=canal_n).max().shift(1)

    # Canal de salida (más rápido): mínimo de 'low' de las canal_n_salida barras previas
    canal_salida_low = low.rolling(canal_n_salida, min_periods=canal_n_salida).min().shift(1)

    # Filtro lento de tendencia y su valor "ma_lento" barras atrás (pendiente)
    sma_lento = close.rolling(ma_lento, min_periods=ma_lento).mean()
    sma_lento_prev = sma_lento.shift(ma_lento)
    sma_lento_pendiente = sma_lento - sma_lento_prev

    # Media rápida usada como salida adicional
    sma_rapido = close.rolling(ma_rapido, min_periods=ma_rapido).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_entrada_high"] = canal_entrada_high
    out["canal_salida_low"] = canal_salida_low
    out["sma_lento"] = sma_lento
    out["sma_lento_prev"] = sma_lento_prev
    out["sma_lento_pendiente"] = sma_lento_pendiente
    out["sma_rapido"] = sma_rapido
    return out


def generate_signals(df, canal_n, ma_lento, ma_rapido):
    ind = indicators(df, canal_n, ma_lento, ma_rapido)
    close = df["close"]

    ruptura_alcista = close > ind["canal_entrada_high"]
    pendiente_positiva = ind["sma_lento_pendiente"] > 0

    entries = (ruptura_alcista & pendiente_positiva).fillna(False)

    ruptura_bajista_rapida = close < ind["canal_salida_low"]
    cruce_bajo_rapida = close < ind["sma_rapido"]

    exits = (ruptura_bajista_rapida | cruce_bajo_rapida).fillna(False)

    return entries, exits