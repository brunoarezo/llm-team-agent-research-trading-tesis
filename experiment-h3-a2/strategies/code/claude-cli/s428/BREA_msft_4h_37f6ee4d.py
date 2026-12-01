import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_barras": (5, 40, "int"),
    "salida_barras": (3, 25, "int"),
    "hold_max": (5, 50, "int"),
}


def indicators(df, canal_barras, salida_barras, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_max = high.shift(1).rolling(window=canal_barras, min_periods=canal_barras).max()
    canal_min = low.shift(1).rolling(window=salida_barras, min_periods=salida_barras).min()

    dist_breakout = close - canal_max
    dist_stop = close - canal_min

    out = pd.DataFrame(
        {
            "canal_max": canal_max,
            "canal_min": canal_min,
            "dist_breakout": dist_breakout,
            "dist_stop": dist_stop,
        },
        index=df.index,
    )
    return out


def generate_signals(df, canal_barras, salida_barras, hold_max):
    close = df["close"]
    ind = indicators(df, canal_barras, salida_barras, hold_max)

    canal_max = ind["canal_max"]
    canal_min = ind["canal_min"]

    raw_entry = close > canal_max
    raw_stop = close < canal_min

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    valid_entry = raw_entry.fillna(False).to_numpy()
    valid_stop = raw_stop.fillna(False).to_numpy()
    idx = df.index

    for i in range(len(idx)):
        if not in_position:
            if valid_entry[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if valid_stop[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits