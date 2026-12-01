import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_n": (10, 120, "int"),
    "exit_n": (3, 30, "int"),
    "atr_stop_mult": (1.0, 5.0, "float"),
    "atr_window": (10, 60, "int"),
}


def indicators(df, entry_n, exit_n, atr_stop_mult, atr_window):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Máximo de entrada: máximo de las entry_n barras ANTERIORES (excluye la actual)
    entry_high = high.shift(1).rolling(window=entry_n, min_periods=entry_n).max()

    # Mínimo de salida: mínimo de las exit_n barras ANTERIORES (excluye la actual)
    exit_low = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    # ATR (True Range medio) usando solo información pasada/actual
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_high"] = entry_high
    out["exit_low"] = exit_low
    out["atr"] = atr
    out["close"] = close
    return out


def generate_signals(df, entry_n, exit_n, atr_stop_mult, atr_window):
    ind = indicators(df, entry_n, exit_n, atr_stop_mult, atr_window)
    close = df["close"]
    entry_high = ind["entry_high"]
    exit_low = ind["exit_low"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None
    stop_price = None

    close_vals = close.values
    entry_high_vals = entry_high.values
    exit_low_vals = exit_low.values
    atr_vals = atr.values

    for i in range(n):
        c = close_vals[i]
        if not in_position:
            eh = entry_high_vals[i]
            if not math.isnan(eh) and c > eh:
                entries.iloc[i] = True
                in_position = True
                entry_price = c
                a = atr_vals[i]
                if not math.isnan(a):
                    stop_price = entry_price - atr_stop_mult * a
                else:
                    stop_price = -np.inf
        else:
            el = exit_low_vals[i]
            breakout_exit = (not math.isnan(el)) and (c < el)
            stop_exit = (stop_price is not None) and (c < stop_price)
            if breakout_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                stop_price = None

    return entries, exits