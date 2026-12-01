import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pct_extremo": (0.10, 0.35, "float"),
    "rango_mult": (1.1, 2.2, "float"),
    "tics_mult": (1.2, 2.2, "float"),
    "atr_lookback": (10, 60, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, pct_extremo, rango_mult, tics_mult, atr_lookback, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = (high - low).abs()
    rango_medio = rango.rolling(atr_lookback, min_periods=atr_lookback).mean()
    rango_ratio = rango / rango_medio

    tics_medio = volume.rolling(atr_lookback, min_periods=atr_lookback).mean()
    tics_ratio = volume / tics_medio

    rango_seguro = rango.replace(0, np.nan)
    posicion_cierre = (high - close) / rango_seguro

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["rango_ratio"] = rango_ratio
    out["tics_medio"] = tics_medio
    out["tics_ratio"] = tics_ratio
    out["posicion_cierre"] = posicion_cierre
    return out


def generate_signals(df, pct_extremo, rango_mult, tics_mult, atr_lookback, hold_bars):
    ind = indicators(df, pct_extremo, rango_mult, tics_mult, atr_lookback, hold_bars)

    cierre_en_extremo = ind["posicion_cierre"] <= pct_extremo
    rango_amplio = ind["rango_ratio"] > rango_mult
    tics_altos = ind["tics_ratio"] > tics_mult

    entries = (cierre_en_extremo & rango_amplio & tics_altos).fillna(False)

    low = df["low"]
    close = df["close"]
    n = len(df)
    entries_arr = entries.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    entry_idx = -1
    entry_low = np.nan
    bars_since_entry = 0
    in_position = False

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            stop_hit = close_arr[i] < entry_low
            time_hit = bars_since_entry >= hold_bars
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False

        if entries_arr[i] and not in_position:
            in_position = True
            entry_idx = i
            entry_low = low_arr[i]
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits