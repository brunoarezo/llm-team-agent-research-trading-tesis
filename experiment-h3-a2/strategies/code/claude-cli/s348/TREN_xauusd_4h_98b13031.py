import pandas as pd
import numpy as np

PARAM_SPACE = {
    "L": (10, 80, "int"),
    "S": (3, 20, "int"),
    "J": (3, 30, "int"),
}


def indicators(df, L, S, J):
    close = df["close"]

    sma = close.rolling(window=L, min_periods=L).mean()
    sma_shifted = sma.shift(S)
    slope = sma - sma_shifted

    prev_close = close.shift(1)
    prev_sma = sma.shift(1)

    donchian_low = df["low"].rolling(window=J, min_periods=J).min()
    prev_donchian_low = donchian_low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["slope"] = slope
    out["prev_close"] = prev_close
    out["prev_sma"] = prev_sma
    out["donchian_low"] = donchian_low
    out["prev_donchian_low"] = prev_donchian_low

    return out


def generate_signals(df, L, S, J):
    ind = indicators(df, L, S, J)

    close = df["close"]
    prev_close = ind["prev_close"]
    prev_sma = ind["prev_sma"]
    slope = ind["slope"]
    prev_donchian_low = ind["prev_donchian_low"]

    entries = (prev_close > prev_sma) & (slope.shift(1) > 0)
    exits = close < prev_donchian_low

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits