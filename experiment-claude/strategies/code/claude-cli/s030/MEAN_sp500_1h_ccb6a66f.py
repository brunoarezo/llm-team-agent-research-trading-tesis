import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (60, 300, "int"),
    "n_atr": (5, 30, "int"),
    "n_corta": (5, 40, "int"),
    "k_desv": (0.5, 3.5, "float"),
    "k_salida": (0.0, 2.0, "float"),
}


def indicators(df, n_larga, n_atr, n_corta, k_desv, k_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()
    sma_corta = close.rolling(window=n_corta, min_periods=n_corta).mean()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    desviacion_norm = (close - sma_larga) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["atr"] = atr
    out["desviacion_norm"] = desviacion_norm
    out["umbral_entrada"] = -k_desv
    out["umbral_salida"] = -k_salida
    return out


def generate_signals(df, n_larga, n_atr, n_corta, k_desv, k_salida):
    ind = indicators(df, n_larga, n_atr, n_corta, k_desv, k_salida)
    close = df["close"]

    desviacion_norm = ind["desviacion_norm"]
    sma_corta = ind["sma_corta"]

    entries = desviacion_norm < -k_desv

    cruce_alcista_corta = (close > sma_corta) & (close.shift(1) <= sma_corta.shift(1))
    reversion_parcial = desviacion_norm > -k_salida

    exits = cruce_alcista_corta | reversion_parcial

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits