import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (20, 100, "int"),
    "ma_n": (10, 60, "int"),
    "ma_lookback": (3, 20, "int"),
    "salida_n": (5, 40, "int"),
}


def indicators(df, don_n, ma_n, ma_lookback, salida_n):
    close = df["close"]

    donchian_high = close.shift(1).rolling(don_n).max()
    donchian_low_exit = close.shift(1).rolling(salida_n).min()

    ma = close.rolling(ma_n).mean()
    ma_prev = ma.shift(ma_lookback)
    ma_slope = ma - ma_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["ma_slope"] = ma_slope
    return out


def generate_signals(df, don_n, ma_n, ma_lookback, salida_n):
    ind = indicators(df, don_n, ma_n, ma_lookback, salida_n)
    close = df["close"]

    slope_positive = ind["ma_slope"] > 0

    entries = (close > ind["donchian_high"]) & slope_positive
    exits = (close < ind["donchian_low_exit"]) | (~slope_positive)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits