import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_lookback": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "rango_mult": (0.8, 2.5, "float"),
    "cola_min": (0.4, 0.9, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_lookback, atr_n, rango_mult, cola_min, hold_max):
    eps = 1e-9

    low = df["low"]
    high = df["high"]
    close = df["close"]

    prev_min_low = low.shift(1).rolling(window=n_lookback, min_periods=n_lookback).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = high - low
    tail_pos = (close - low) / (bar_range + eps)

    swept_and_recovered = (low < prev_min_low) & (close > prev_min_low)
    tail_ok = tail_pos > cola_min
    expansion_ok = bar_range > (rango_mult * atr)

    out = pd.DataFrame(index=df.index)
    out["prev_min_low"] = prev_min_low
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["tail_pos"] = tail_pos
    out["swept_and_recovered"] = swept_and_recovered.astype(float)
    out["tail_ok"] = tail_ok.astype(float)
    out["expansion_ok"] = expansion_ok.astype(float)

    return out


def generate_signals(df, n_lookback, atr_n, rango_mult, cola_min, hold_max):
    eps = 1e-9

    low = df["low"]
    high = df["high"]
    close = df["close"]

    prev_min_low = low.shift(1).rolling(window=n_lookback, min_periods=n_lookback).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = high - low
    tail_pos = (close - low) / (bar_range + eps)

    swept_and_recovered = (low < prev_min_low) & (close > prev_min_low)
    tail_ok = tail_pos > cola_min
    expansion_ok = bar_range > (rango_mult * atr)

    entries = (swept_and_recovered & tail_ok & expansion_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_high = np.nan
    entry_low = np.nan
    bars_in_trade = 0
    in_position = False

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = close_vals[i] > entry_high
            hit_stop = close_vals[i] < entry_low
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_vals[i] = True
                in_position = False
                entry_high = np.nan
                entry_low = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_high = high_vals[i]
            entry_low = low_vals[i]
            bars_in_trade = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits