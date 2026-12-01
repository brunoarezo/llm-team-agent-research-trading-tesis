import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_corta": (5, 30, "int"),
    "sma_larga": (30, 100, "int"),
    "lookback": (10, 60, "int"),
    "retro_min": (0.003, 0.02, "float"),
    "retro_max": (0.015, 0.05, "float"),
}


def indicators(df, sma_corta, sma_larga, lookback, retro_min, retro_max):
    close = df["close"]

    sma_corta_s = close.rolling(sma_corta).mean()
    sma_larga_s = close.rolling(sma_larga).mean()

    # Máximo de las últimas `lookback` barras, usando solo info pasada
    # (incluye la barra actual cerrada, no barras futuras).
    max_lookback = close.rolling(lookback).max()

    retroceso = (max_lookback - close) / max_lookback

    out = pd.DataFrame(index=df.index)
    out["sma_corta"] = sma_corta_s
    out["sma_larga"] = sma_larga_s
    out["max_lookback"] = max_lookback
    out["retroceso"] = retroceso
    return out


def generate_signals(df, sma_corta, sma_larga, lookback, retro_min, retro_max):
    ind = indicators(df, sma_corta, sma_larga, lookback, retro_min, retro_max)
    close = df["close"]

    sma_corta_s = ind["sma_corta"]
    sma_larga_s = ind["sma_larga"]
    retroceso = ind["retroceso"]

    estructura_carry = (close < sma_corta_s) & (close > sma_larga_s)
    retro_contenido = (retroceso >= retro_min) & (retroceso <= retro_max)

    entries = (estructura_carry & retro_contenido).fillna(False)

    exits = ((close > sma_corta_s) | (close < sma_larga_s)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits