import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ema_len": (50, 700, "int"),
    "atr_len": (10, 320, "int"),
    "k_entrada": (0.0, 1.5, "float"),
    "k_salida": (0.3, 3.5, "float"),
}


def indicators(df, ema_len, atr_len, k_entrada, k_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema = close.ewm(span=ema_len, adjust=False, min_periods=ema_len).mean()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()

    banda_entrada = ema + k_entrada * atr
    banda_salida = ema - k_salida * atr

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["atr"] = atr
    out["banda_entrada"] = banda_entrada
    out["banda_salida"] = banda_salida
    out["dist_entrada"] = close - banda_entrada
    out["dist_salida"] = close - banda_salida

    return out


def generate_signals(df, ema_len, atr_len, k_entrada, k_salida):
    ind = indicators(df, ema_len, atr_len, k_entrada, k_salida)

    close = df["close"]
    valid = ind["ema"].notna() & ind["atr"].notna()

    entries = (close > ind["banda_entrada"]) & valid
    exits = (close < ind["banda_salida"]) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits