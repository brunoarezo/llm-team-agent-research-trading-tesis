import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_loc_max": (0.10, 0.45, "float"),
    "tick_mult": (1.2, 3.0, "float"),
    "range_mult": (1.0, 2.5, "float"),
    "vol_lookback": (10, 40, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, close_loc_max, tick_mult, range_mult, vol_lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    safe_range = bar_range.replace(0.0, np.nan)

    close_loc = (close - low) / safe_range

    # Medias de las vol_lookback barras ANTERIORES, excluyendo la actual.
    vol_mean_prev = volume.rolling(vol_lookback).mean().shift(1)
    range_mean_prev = bar_range.rolling(vol_lookback).mean().shift(1)

    vol_ratio = volume / vol_mean_prev
    range_ratio = bar_range / range_mean_prev

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["close_loc"] = close_loc
    out["vol_mean_prev"] = vol_mean_prev
    out["range_mean_prev"] = range_mean_prev
    out["vol_ratio"] = vol_ratio
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, close_loc_max, tick_mult, range_mult, vol_lookback, hold_max):
    ind = indicators(df, close_loc_max, tick_mult, range_mult, vol_lookback, hold_max)

    high = df["high"]
    close = df["close"]
    low = df["low"]
    bar_range = high - low

    cond_close_loc = (ind["close_loc"] < close_loc_max) & (bar_range > 0)
    cond_tick = ind["vol_ratio"] > tick_mult
    cond_range = ind["range_ratio"] > range_mult

    entries = (cond_close_loc & cond_tick & cond_range).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = high.to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        entry_high = high_vals[i]
        limit = min(i + hold_max, n - 1)
        exit_pos = None
        for j in range(i + 1, limit + 1):
            if close_vals[j] > entry_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits