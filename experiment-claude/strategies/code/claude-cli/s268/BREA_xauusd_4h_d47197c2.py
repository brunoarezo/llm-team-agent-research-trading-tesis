import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_donchian": (10, 60, "int"),
    "mult_vol": (0.8, 2.5, "float"),
    "n_salida": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_donchian, mult_vol, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    n_donchian = int(n_donchian)
    n_salida = int(n_salida)
    hold_max = int(hold_max)

    donchian_high = high.rolling(n_donchian).max().shift(1)
    donchian_low_exit = low.rolling(n_salida).min().shift(1)

    vol_mean_prev = volume.rolling(n_donchian).mean().shift(1)
    vol_ratio = volume / vol_mean_prev

    breakout_level = donchian_high
    exit_level = donchian_low_exit

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = exit_level
    out["vol_mean_prev"] = vol_mean_prev
    out["vol_ratio"] = vol_ratio
    out["breakout_level"] = breakout_level
    out["exit_level"] = exit_level

    return out


def generate_signals(df, n_donchian, mult_vol, n_salida, hold_max):
    close = df["close"]
    ind = indicators(df, n_donchian, mult_vol, n_salida, hold_max)

    hold_max = int(hold_max)

    raw_entry = (close > ind["breakout_level"]) & (ind["vol_ratio"] > mult_vol)
    raw_entry = raw_entry.fillna(False)

    raw_exit_level = (close < ind["exit_level"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_exit_level.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if raw_exit_vals[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits