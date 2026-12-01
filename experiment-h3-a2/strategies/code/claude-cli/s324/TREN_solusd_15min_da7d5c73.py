import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (40, 200, "int"),
    "ma_lenta": (50, 300, "int"),
    "ma_rapida": (5, 40, "int"),
    "donchian_salida": (10, 80, "int"),
}


def indicators(df, donchian_n, ma_lenta, ma_rapida, donchian_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(donchian_n).max()
    donchian_low_exit = low.shift(1).rolling(donchian_salida).min()
    sma_lenta = close.rolling(ma_lenta).mean()
    sma_rapida = close.rolling(ma_rapida).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    return out


def generate_signals(df, donchian_n, ma_lenta, ma_rapida, donchian_salida):
    ind = indicators(df, donchian_n, ma_lenta, ma_rapida, donchian_salida)
    close = df["close"]

    entries = (close > ind["donchian_high"]) & (close > ind["sma_lenta"])
    exits = (close < ind["sma_rapida"]) | (close < ind["donchian_low_exit"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits