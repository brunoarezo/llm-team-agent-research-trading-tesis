import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal": (10, 80, "int"),
    "atr_len": (5, 50, "int"),
    "coil_atr": (0.2, 1.5, "float"),
    "barras_coil": (2, 8, "int"),
    "salida_canal": (3, 25, "int"),
}


def indicators(df, canal, atr_len, coil_atr, barras_coil, salida_canal):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hh = high.rolling(canal).max().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    dist_to_hh = hh - close
    coil_threshold = coil_atr * atr
    is_coiled = dist_to_hh < coil_threshold

    window = barras_coil + 2
    coil_count = is_coiled.rolling(window).sum()

    exit_low = low.rolling(salida_canal).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["hh"] = hh
    out["atr"] = atr
    out["dist_to_hh"] = dist_to_hh
    out["coil_threshold"] = coil_threshold
    out["is_coiled"] = is_coiled
    out["coil_count"] = coil_count
    out["exit_low"] = exit_low
    return out


def generate_signals(df, canal, atr_len, coil_atr, barras_coil, salida_canal):
    close = df["close"]
    ind = indicators(df, canal, atr_len, coil_atr, barras_coil, salida_canal)

    enroscado = ind["coil_count"] >= barras_coil
    ruptura = close > ind["hh"]

    entries = (enroscado & ruptura).fillna(False)
    exits = (close < ind["exit_low"]).fillna(False)

    return entries, exits