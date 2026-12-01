import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 70, "int"),
    "exit_lookback": (5, 30, "int"),
    "vol_mult": (1.0, 2.5, "float"),
}


def indicators(df, lookback, exit_lookback, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal superior desplazado una barra (no incluye la barra actual)
    entry_channel = high.rolling(lookback).max().shift(1)

    # Canal inferior corto desplazado una barra, para la salida
    exit_channel = low.rolling(exit_lookback).min().shift(1)

    # Mediana de volumen de tics de las últimas 50 barras, excluyendo la barra actual
    vol_median = volume.shift(1).rolling(50).median()
    vol_threshold = vol_median * vol_mult

    # Punto medio de la barra actual para detectar cierre en mitad alta
    mid_point = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["entry_channel"] = entry_channel
    out["exit_channel"] = exit_channel
    out["vol_median"] = vol_median
    out["vol_threshold"] = vol_threshold
    out["mid_point"] = mid_point
    out["volume"] = volume
    out["close"] = close
    return out


def generate_signals(df, lookback, exit_lookback, vol_mult):
    ind = indicators(df, lookback, exit_lookback, vol_mult)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    breakout = close > ind["entry_channel"]
    vol_expansion = volume > ind["vol_threshold"]
    upper_half_close = close > ind["mid_point"]

    entries = breakout & vol_expansion & upper_half_close
    entries = entries.fillna(False)

    exits = close < ind["exit_channel"]
    exits = exits.fillna(False)

    return entries, exits