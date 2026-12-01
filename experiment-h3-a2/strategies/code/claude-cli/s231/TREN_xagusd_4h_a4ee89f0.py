import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (15, 60, "int"),
    "ma_larga": (50, 250, "int"),
    "pendiente_n": (10, 60, "int"),
    "salida_n": (5, 30, "int"),
}


def indicators(df, donchian_n, ma_larga, pendiente_n, salida_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de entrada: máximo de las N barras previas, excluyendo la actual
    donchian_high = high.rolling(donchian_n).max().shift(1)

    # Canal de salida: mínimo de las M barras previas, excluyendo la actual
    donchian_low_exit = low.rolling(salida_n).min().shift(1)

    # Media móvil larga y su pendiente (comparada contra su valor N barras atrás)
    ma_long = close.rolling(ma_larga).mean()
    ma_long_prev = ma_long.shift(pendiente_n)
    ma_slope = ma_long - ma_long_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["ma_long"] = ma_long
    out["ma_long_prev"] = ma_long_prev
    out["ma_slope"] = ma_slope
    out["close"] = close
    return out


def generate_signals(df, donchian_n, ma_larga, pendiente_n, salida_n):
    ind = indicators(df, donchian_n, ma_larga, pendiente_n, salida_n)

    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    trend_up = ind["ma_slope"] > 0
    above_ma = close > ind["ma_long"]

    entries = breakout_up & trend_up & above_ma
    entries = entries.fillna(False)

    exit_channel = close < ind["donchian_low_exit"]
    exit_ma = close < ind["ma_long"]

    exits = exit_channel | exit_ma
    exits = exits.fillna(False)

    return entries, exits