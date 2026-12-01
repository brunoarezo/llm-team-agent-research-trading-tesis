import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "ma_n": (10, 60, "int"),
    "slope_lag": (3, 20, "int"),
}


def indicators(df, don_n, ma_n, slope_lag):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    exit_n = max(int(don_n // 2), 2)

    # Canal de entrada: máximo/mínimo de las don_n barras previas, excluyendo la actual
    entry_upper = high.rolling(don_n).max().shift(1)
    # Canal de salida: mínimo de las exit_n barras previas, excluyendo la actual
    exit_lower = low.rolling(exit_n).min().shift(1)

    ma = close.rolling(ma_n).mean()
    ma_prev = ma.shift(slope_lag)
    slope = ma - ma_prev

    out = pd.DataFrame(index=df.index)
    out["entry_upper"] = entry_upper
    out["exit_lower"] = exit_lower
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["slope"] = slope

    return out


def generate_signals(df, don_n, ma_n, slope_lag):
    ind = indicators(df, don_n, ma_n, slope_lag)

    close = df["close"]

    breakout_up = close > ind["entry_upper"]
    slope_positive = ind["slope"] > 0
    entries = (breakout_up & slope_positive).fillna(False)

    breakout_down = close < ind["exit_lower"]
    slope_negative = ind["slope"] < 0
    exits = (breakout_down | slope_negative).fillna(False)

    return entries, exits