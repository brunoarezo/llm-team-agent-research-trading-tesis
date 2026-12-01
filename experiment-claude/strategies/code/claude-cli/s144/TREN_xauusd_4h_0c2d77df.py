import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_largo": (80, 250, "int"),
    "ema_corto": (10, 40, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "slope_n": (3, 20, "int"),
}


def indicators(df, ema_largo, ema_corto, atr_n, k_atr, slope_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_l = close.ewm(span=ema_largo, adjust=False).mean()
    ema_c = close.ewm(span=ema_corto, adjust=False).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(span=atr_n, adjust=False).mean()

    keltner_lower = ema_c - k_atr * atr

    ema_l_slope = ema_l - ema_l.shift(slope_n)

    out = pd.DataFrame(index=df.index)
    out["ema_largo"] = ema_l
    out["ema_corto"] = ema_c
    out["atr"] = atr
    out["keltner_lower"] = keltner_lower
    out["ema_largo_slope"] = ema_l_slope
    return out


def generate_signals(df, ema_largo, ema_corto, atr_n, k_atr, slope_n):
    ind = indicators(df, ema_largo, ema_corto, atr_n, k_atr, slope_n)
    close = df["close"]

    uptrend = (close > ind["ema_largo"]) & (ind["ema_largo_slope"] > 0)
    pullback = close <= ind["keltner_lower"]

    entries = (uptrend & pullback).fillna(False)

    exits = ((close >= ind["ema_corto"]) | (close < ind["ema_largo"])).fillna(False)

    return entries, exits