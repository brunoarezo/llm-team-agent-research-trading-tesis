import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "n_vol": (10, 60, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "n_salida": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_rango, n_vol, mult_vol, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    range_high = high.rolling(n_rango).max().shift(1)
    range_low_exit = low.rolling(n_salida).min().shift(1)
    vol_avg = volume.rolling(n_vol).mean().shift(1)
    vol_threshold = mult_vol * vol_avg

    breakout_strength = close - range_high
    volume_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["range_high"] = range_high
    out["range_low_exit"] = range_low_exit
    out["vol_avg"] = vol_avg
    out["vol_threshold"] = vol_threshold
    out["breakout_strength"] = breakout_strength
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, n_rango, n_vol, mult_vol, n_salida, hold_max):
    ind = indicators(df, n_rango, n_vol, mult_vol, n_salida, hold_max)
    close = df["close"]
    volume = df["volume"]

    entries = (close > ind["range_high"]) & (volume > ind["vol_threshold"])
    entries = entries.fillna(False)

    exit_range = (close < ind["range_low_exit"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_range_arr = exit_range.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_range_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits