import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "k_band": (1.0, 3.0, "float"),
    "range_pct": (40.0, 80.0, "float"),
    "hold_max": (5, 60, "int"),
    "stop_band": (0.5, 3.0, "float"),
}


def indicators(df, lookback, k_band, range_pct, hold_max, stop_band):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(lookback).mean()
    sd = close.rolling(lookback).std()
    banda_inf = ma - k_band * sd

    rango = (high - low).rolling(lookback).mean()
    window = 4 * lookback
    rango_pct = rango.rolling(window).quantile(range_pct / 100.0)

    stop_level = banda_inf - stop_band * sd

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["banda_inf"] = banda_inf
    out["rango"] = rango
    out["rango_pct"] = rango_pct
    out["stop_level"] = stop_level
    return out


def generate_signals(df, lookback, k_band, range_pct, hold_max, stop_band):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, lookback, k_band, range_pct, hold_max, stop_band)
    ma = ind["ma"]
    banda_inf = ind["banda_inf"]
    rango = ind["rango"]
    rango_pct = ind["rango_pct"]
    stop_level = ind["stop_level"]

    prev_close = close.shift(1)
    prev_banda_inf = banda_inf.shift(1)

    cruce_abajo = (prev_close >= prev_banda_inf) & (close < banda_inf)
    regimen_rango = rango <= rango_pct
    absorcion = close > low

    entries = cruce_abajo & regimen_rango & absorcion
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    ma_vals = ma.values
    stop_vals = stop_level.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            reached_mean = (not np.isnan(ma_vals[i])) and close_vals[i] >= ma_vals[i]
            hit_stop = (not np.isnan(stop_vals[i])) and close_vals[i] <= stop_vals[i]
            timed_out = bars_held >= hold_max

            if reached_mean or hit_stop or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i

    return entries, exits