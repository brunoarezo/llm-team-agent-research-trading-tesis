import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_periodo": (30, 90, "int"),
    "retroceso_periodo": (2, 8, "int"),
    "sma_periodo": (50, 150, "int"),
    "extension_periodo": (10, 40, "int"),
}


def indicators(df, mom_periodo, retroceso_periodo, sma_periodo, extension_periodo):
    close = df["close"]

    momentum = close - close.shift(mom_periodo)
    sma = close.rolling(sma_periodo).mean()
    max_retroceso = close.shift(1).rolling(retroceso_periodo).max()
    max_extension = close.shift(1).rolling(extension_periodo).max()

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["sma"] = sma
    out["max_retroceso"] = max_retroceso
    out["max_extension"] = max_extension
    return out


def generate_signals(df, mom_periodo, retroceso_periodo, sma_periodo, extension_periodo):
    close = df["close"]

    close_pasado = close.shift(mom_periodo)
    sma = close.rolling(sma_periodo).mean()
    max_retroceso = close.shift(1).rolling(retroceso_periodo).max()
    max_extension = close.shift(1).rolling(extension_periodo).max()

    tendencia_alcista = close > close_pasado
    en_retroceso = close < max_retroceso
    sobre_media = close > sma

    entries = tendencia_alcista & en_retroceso & sobre_media

    tendencia_bajista = close < close_pasado
    toma_beneficio = close > max_extension

    exits = tendencia_bajista | toma_beneficio

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits