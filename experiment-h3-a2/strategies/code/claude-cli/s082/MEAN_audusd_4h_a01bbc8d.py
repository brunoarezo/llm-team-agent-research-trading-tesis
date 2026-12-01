import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (40, 200, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "hold_max": (6, 90, "int"),
}


def indicators(df, ma_n, k_entry, hold_max):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    sd = close.rolling(window=ma_n, min_periods=ma_n).std()
    lower_band = ma - k_entry * sd

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    return out


def generate_signals(df, ma_n, k_entry, hold_max):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, ma_n, k_entry, hold_max)
    ma = ind["ma"]
    lower_band = ind["lower_band"]

    # Reversión confirmada: cierre por debajo de la banda inferior y ruptura
    # del máximo de la barra previa (dato ya cerrado, sin lookahead).
    prev_high = high.shift(1)
    raw_entry = ((close < lower_band) & (close > prev_high)).fillna(False)

    exit_mean = (close > ma).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    exit_mean_arr = exit_mean.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_mean_arr[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits