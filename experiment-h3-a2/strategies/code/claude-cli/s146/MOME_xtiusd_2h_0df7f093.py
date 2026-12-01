import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "ma_larga": (30, 150, "int"),
    "salida_n": (5, 40, "int"),
}


def indicators(df, donchian_n, ma_larga, salida_n):
    close = df["close"]

    donchian_high = close.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(window=salida_n, min_periods=salida_n).min()
    ma_larga_val = close.rolling(window=ma_larga, min_periods=ma_larga).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["ma_larga"] = ma_larga_val
    return out


def generate_signals(df, donchian_n, ma_larga, salida_n):
    ind = indicators(df, donchian_n, ma_larga, salida_n)

    close = ind["close"]
    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    ma_larga_val = ind["ma_larga"]

    entries = (close > donchian_high) & (close > ma_larga_val)
    exits = (close < donchian_low_exit) | (close < ma_larga_val)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits