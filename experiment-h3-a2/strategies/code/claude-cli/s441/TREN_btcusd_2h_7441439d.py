import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_larga": (100, 250, "int"),
    "ma_corta": (10, 30, "int"),
    "pend_len": (10, 60, "int"),
}


def indicators(df, ma_larga, ma_corta, pend_len):
    close = df["close"]

    ma_larga_s = close.rolling(window=ma_larga, min_periods=ma_larga).mean()
    ma_corta_s = close.rolling(window=ma_corta, min_periods=ma_corta).mean()

    ma_larga_prev = ma_larga_s.shift(pend_len)
    pendiente_larga = ma_larga_s - ma_larga_prev

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga_s
    out["ma_corta"] = ma_corta_s
    out["pendiente_larga"] = pendiente_larga
    out["close_sobre_ma_larga"] = close - ma_larga_s
    out["close_sobre_ma_corta"] = close - ma_corta_s

    return out


def generate_signals(df, ma_larga, ma_corta, pend_len):
    ind = indicators(df, ma_larga, ma_corta, pend_len)
    close = df["close"]

    ma_larga_s = ind["ma_larga"]
    ma_corta_s = ind["ma_corta"]
    pendiente_larga = ind["pendiente_larga"]

    cond_precio_sobre_larga = close > ma_larga_s
    cond_pendiente_positiva = pendiente_larga > 0
    cond_precio_sobre_corta = close > ma_corta_s

    entries = cond_precio_sobre_larga & cond_pendiente_positiva & cond_precio_sobre_corta

    cond_pierde_corta = close < ma_corta_s
    cond_pendiente_negativa = pendiente_larga < 0

    exits = cond_pierde_corta | cond_pendiente_negativa

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits