import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (40, 160, "int"),   # ventana de la media/desviación larga (4h): ~2-3 semanas de trading
    "entry_k": (1.0, 3.0, "float"), # numero de desviaciones tipicas para considerar extendida la caida
    "ret_n": (2, 10, "int"),        # barras para confirmar que la desviacion viene de un empuje bajista
    "hold_max": (10, 60, "int"),    # barras maximas en posicion antes de forzar la salida
}


def indicators(df, lookback, entry_k, ret_n, hold_max):
    close = df["close"]

    sma = close.rolling(lookback, min_periods=lookback).mean()
    sd = close.rolling(lookback, min_periods=lookback).std()
    lower_band = sma - entry_k * sd
    ret_n_val = close.pct_change(ret_n)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["ret_n"] = ret_n_val
    return out


def generate_signals(df, lookback, entry_k, ret_n, hold_max):
    ind = indicators(df, lookback, entry_k, ret_n, hold_max)

    close = df["close"]
    open_ = df["open"]
    sma = ind["sma"]
    lower_band = ind["lower_band"]
    ret_n_val = ind["ret_n"]

    # condicion de entrada evaluada solo con datos hasta la barra actual (cerrada)
    cond_entry = (close < lower_band) & (ret_n_val < 0) & (close > open_)
    cond_entry = cond_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if cond_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            back_to_mean = pd.notna(sma.iloc[i]) and close.iloc[i] > sma.iloc[i]
            time_stop = bars_held >= hold_max
            if back_to_mean or time_stop:
                exits.iloc[i] = True
                in_position = False

    return entries, exits