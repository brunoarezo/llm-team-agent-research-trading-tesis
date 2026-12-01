import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_lookback": (20, 150, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "vol_lookback": (20, 150, "int"),
    "exit_lookback": (5, 50, "int"),
}


def indicators(df, donchian_lookback, vol_mult, vol_lookback, exit_lookback):
    close = df["close"]
    volume = df["volume"]

    # Máximo de las últimas donchian_lookback barras, EXCLUYENDO la barra actual
    donchian_high = close.rolling(donchian_lookback).max().shift(1)

    # Mínimo de las últimas exit_lookback barras, EXCLUYENDO la barra actual
    donchian_low_exit = close.rolling(exit_lookback).min().shift(1)

    # Media de volumen de las últimas vol_lookback barras, EXCLUYENDO la barra actual
    vol_avg = volume.rolling(vol_lookback).mean().shift(1)
    vol_threshold = vol_avg * vol_mult

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_avg"] = vol_avg
    out["vol_threshold"] = vol_threshold
    out["volume"] = volume
    out["close"] = close
    return out


def generate_signals(df, donchian_lookback, vol_mult, vol_lookback, exit_lookback):
    ind = indicators(df, donchian_lookback, vol_mult, vol_lookback, exit_lookback)

    close = df["close"]
    volume = df["volume"]

    breakout = close > ind["donchian_high"]
    volume_expansion = volume > ind["vol_threshold"]

    entries = (breakout & volume_expansion).fillna(False)

    exits = (close < ind["donchian_low_exit"]).fillna(False)

    return entries, exits