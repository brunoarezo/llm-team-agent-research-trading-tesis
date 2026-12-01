import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "er_n": (5, 30, "int"),
    "donchian_n": (10, 60, "int"),
    "er_min": (0.15, 0.65, "float"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, er_n, donchian_n, er_min, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Ratio de eficiencia de Kaufman: desplazamiento neto / recorrido total
    net_change = (close - close.shift(er_n)).abs()
    path_length = close.diff().abs().rolling(window=er_n, min_periods=er_n).sum()
    er = net_change / path_length
    er = er.replace([np.inf, -np.inf], np.nan)
    er = er.fillna(0.0)

    # Canal de entrada: máximo de las donchian_n barras previas, excluida la actual
    donchian_high = high.rolling(window=donchian_n, min_periods=donchian_n).max().shift(1)

    # Canal de salida: mínimo de las exit_n barras previas, excluida la actual
    donchian_low_exit = low.rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["er"] = er
    out["donchian_high_entry"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["er_min_threshold"] = er_min
    out["er_exit_threshold"] = er_min / 2.0

    return out


def generate_signals(df, er_n, donchian_n, er_min, exit_n):
    ind = indicators(df, er_n, donchian_n, er_min, exit_n)
    close = df["close"]

    er = ind["er"]
    donchian_high = ind["donchian_high_entry"]
    donchian_low_exit = ind["donchian_low_exit"]

    breakout = close > donchian_high
    efficient = er >= er_min
    entries = (breakout & efficient).fillna(False)

    breakdown = close < donchian_low_exit
    inefficient = er < (er_min / 2.0)
    exits = (breakdown | inefficient).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits