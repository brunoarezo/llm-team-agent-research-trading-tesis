import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "don_n": (15, 45, "int"),
    "vol_mult": (1.1, 2.5, "float"),
    "vol_lookback": (30, 80, "int"),
    "trail_n": (5, 25, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, don_n, vol_mult, vol_lookback, trail_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Máximo de las don_n barras cerradas anteriores (excluye la barra actual)
    donchian_high = high.rolling(don_n).max().shift(1)

    # Media de volumen de las últimas vol_lookback barras cerradas (excluye la actual)
    vol_avg = volume.rolling(vol_lookback).mean().shift(1)
    vol_ratio = volume / vol_avg

    # Posición del cierre dentro del rango de la propia barra
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    # Mínimo estructural de las últimas trail_n barras cerradas (excluye la actual)
    trail_low = low.rolling(trail_n).min().shift(1)

    breakout_strength = close - donchian_high

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["trail_low"] = trail_low
    out["breakout_strength"] = breakout_strength
    return out


def generate_signals(df, don_n, vol_mult, vol_lookback, trail_n, hold_max):
    close = df["close"]
    ind = indicators(df, don_n, vol_mult, vol_lookback, trail_n, hold_max)

    donchian_high = ind["donchian_high"]
    vol_ratio = ind["vol_ratio"]
    close_position = ind["close_position"]
    trail_low = ind["trail_low"]

    cond_breakout = close > donchian_high
    cond_activity = vol_ratio > vol_mult
    cond_strength = close_position > (2.0 / 3.0)

    raw_entry = cond_breakout & cond_activity & cond_strength
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_arr = raw_entry.to_numpy()
    close_arr = close.to_numpy()
    trail_low_arr = trail_low.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            tl = trail_low_arr[i]
            structural_exit = (not math.isnan(tl)) and (close_arr[i] < tl)
            time_exit = bars_held >= hold_max
            if structural_exit or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits