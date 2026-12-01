import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_len": (60, 400, "int"),
    "fast_len": (10, 80, "int"),
    "pos_min": (0.5, 0.9, "float"),
    "exit_len": (5, 40, "int"),
    "pos_exit": (0.2, 0.6, "float"),
}


def indicators(df, slow_len, fast_len, pos_min, exit_len, pos_exit):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal lento (incluye la barra actual, que ya está cerrada)
    slow_high = high.rolling(slow_len).max()
    slow_low = low.rolling(slow_len).min()
    span = (slow_high - slow_low).replace(0, np.nan)
    pos = (close - slow_low) / span
    pos_prev = pos.shift(1)

    # Canal rápido para la ruptura de entrada: máximo de las fast_len barras
    # PREVIAS, excluyendo la barra actual (shift(1) antes de comparar con close).
    fast_high = high.rolling(fast_len).max().shift(1)

    # Canal de salida (stop que se arrastra): mínimo de las exit_len barras
    # previas, excluyendo la barra actual.
    exit_low = low.rolling(exit_len).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["slow_high"] = slow_high
    out["slow_low"] = slow_low
    out["pos"] = pos
    out["pos_prev"] = pos_prev
    out["fast_high"] = fast_high
    out["exit_low"] = exit_low
    out["pos_min"] = pos_min
    out["pos_exit"] = pos_exit
    return out


def generate_signals(df, slow_len, fast_len, pos_min, exit_len, pos_exit):
    ind = indicators(df, slow_len, fast_len, pos_min, exit_len, pos_exit)
    close = df["close"]

    entries = (close > ind["fast_high"]) & (ind["pos_prev"] > pos_min)
    exits = (close < ind["exit_low"]) | (ind["pos"] < pos_exit)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits