import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 100, "int"),
    "vol_n": (5, 30, "int"),
    "vol_ratio": (1.0, 2.0, "float"),
    "salida_n": (10, 50, "int"),
}


def indicators(df, donchian_n, vol_n, vol_ratio, salida_n):
    close = df["close"]
    volume = df["volume"]

    # Canal de Donchian de entrada sobre cierres, excluyendo la barra en curso:
    # se desplaza la serie un periodo antes de calcular el rolling max.
    donchian_high = close.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()

    # Canal opuesto (más corto) para la salida, también excluyendo la barra en curso.
    donchian_low_exit = close.shift(1).rolling(window=salida_n, min_periods=salida_n).min()

    # Participación: media corta de volumen de tics frente a su media larga (5x).
    vol_ma_short = volume.rolling(window=vol_n, min_periods=vol_n).mean()
    vol_ma_long = volume.rolling(window=vol_n * 5, min_periods=vol_n * 5).mean()
    vol_participation = vol_ma_short / vol_ma_long

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_ma_short"] = vol_ma_short
    out["vol_ma_long"] = vol_ma_long
    out["vol_participation"] = vol_participation
    out["vol_ratio_threshold"] = vol_ratio
    return out


def generate_signals(df, donchian_n, vol_n, vol_ratio, salida_n):
    ind = indicators(df, donchian_n, vol_n, vol_ratio, salida_n)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    participation_ok = ind["vol_participation"] >= vol_ratio

    entries = (breakout & participation_ok).fillna(False)

    exits = (close < ind["donchian_low_exit"]).fillna(False)

    return entries, exits