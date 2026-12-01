import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 40, "int"),
    "pers_n": (15, 50, "int"),
    "pers_k": (0.40, 0.70, "float"),
    "exit_n": (5, 25, "int"),
    "hold_max": (30, 120, "int"),
}


def indicators(df, don_n, pers_n, pers_k, exit_n, hold_max):
    close = df["close"]
    open_ = df["open"]

    # Máximo de canal (Donchian) de las don_n barras previas, excluyendo la actual
    donchian_high = close.shift(1).rolling(window=don_n, min_periods=don_n).max()

    # Persistencia direccional: proporción de barras alcistas (close > open)
    # en las últimas pers_n barras, incluyendo la actual (ya cerrada)
    bull_bar = (close > open_).astype(float)
    persistence_ratio = bull_bar.rolling(window=pers_n, min_periods=pers_n).mean()

    # SMA de salida
    exit_sma = close.rolling(window=exit_n, min_periods=exit_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["persistence_ratio"] = persistence_ratio
    out["pers_k"] = pers_k
    out["exit_sma"] = exit_sma
    return out


def generate_signals(df, don_n, pers_n, pers_k, exit_n, hold_max):
    close = df["close"]

    ind = indicators(df, don_n, pers_n, pers_k, exit_n, hold_max)
    donchian_high = ind["donchian_high"]
    persistence_ratio = ind["persistence_ratio"]
    exit_sma = ind["exit_sma"]

    breakout = close > donchian_high
    persistent = persistence_ratio > pers_k

    raw_entry = (breakout & persistent).fillna(False)
    raw_exit_rule = (close < exit_sma).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = raw_entry.to_numpy()
    exit_vals = raw_exit_rule.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_vals[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits