import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "long_n": (80, 300, "int"),
    "max_dist": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, k, long_n, max_dist, hold_max):
    close = df["close"]

    ma_short = close.rolling(ma_n).mean()
    std_short = close.rolling(ma_n).std()
    lower_band = ma_short - k * std_short

    ma_long = close.rolling(long_n).mean()
    std_long = close.rolling(long_n).std()

    dist_to_long = (close - ma_long) / std_long

    out = pd.DataFrame(index=df.index)
    out["ma_short"] = ma_short
    out["std_short"] = std_short
    out["lower_band"] = lower_band
    out["ma_long"] = ma_long
    out["std_long"] = std_long
    out["dist_to_long"] = dist_to_long
    return out


def generate_signals(df, ma_n, k, long_n, max_dist, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, k, long_n, max_dist, hold_max)

    # Solo información de barras cerradas: usamos el valor previo (shift(1))
    prev_close = close.shift(1)
    prev_lower_band = ind["lower_band"].shift(1)
    prev_dist_to_long = ind["dist_to_long"].shift(1)

    below_band = prev_close < prev_lower_band
    not_structural = prev_dist_to_long > -max_dist

    entries = (below_band & not_structural).fillna(False)

    # Salida: cierre vuelve por encima de la media corta (con datos ya cerrados)
    exit_ma_cross = (prev_close > ind["ma_short"].shift(1)).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entries_arr = entries.to_numpy()
    exit_ma_arr = exit_ma_cross.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0
    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_ma_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits