import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entrada_n": (25, 80, "int"),
    "salida_n": (10, 40, "int"),
    "ma_n": (10, 60, "int"),
    "pendiente_n": (3, 20, "int"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, entrada_n, salida_n, ma_n, pendiente_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high_entry = high.rolling(entrada_n).max().shift(1)
    donchian_low_exit = low.rolling(salida_n).min().shift(1)

    ma = close.rolling(ma_n).mean()
    ma_ref = ma.shift(pendiente_n)
    ma_slope = ma - ma_ref

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["ma"] = ma
    out["ma_ref"] = ma_ref
    out["ma_slope"] = ma_slope
    out["hold_max"] = hold_max
    return out


def generate_signals(df, entrada_n, salida_n, ma_n, pendiente_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high_entry = high.rolling(entrada_n).max().shift(1)
    donchian_low_exit = low.rolling(salida_n).min().shift(1)

    ma = close.rolling(ma_n).mean()
    ma_ref = ma.shift(pendiente_n)
    slope_positive = ma > ma_ref

    breakout = close > donchian_high_entry
    entries = breakout & slope_positive
    entries = entries.fillna(False)

    exit_channel = close < donchian_low_exit
    exit_channel = exit_channel.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_channel.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_channel_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits