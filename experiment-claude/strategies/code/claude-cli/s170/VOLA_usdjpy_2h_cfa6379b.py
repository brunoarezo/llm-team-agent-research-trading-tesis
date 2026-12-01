import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "k_atr": (0.1, 3.0, "float"),
    "vol_mult": (0.5, 3.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, lookback, atr_n, k_atr, vol_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Todo se calcula sobre barras cerradas previas (shift(1) excluye la barra actual)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    range_high = high.rolling(lookback, min_periods=lookback).max().shift(1)
    vol_avg = volume.rolling(lookback, min_periods=lookback).mean().shift(1)

    exit_lookback = max(2, int(round(lookback / 2)))
    exit_low = low.rolling(exit_lookback, min_periods=exit_lookback).min().shift(1)

    breakout_level = range_high + k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_high"] = range_high
    out["breakout_level"] = breakout_level
    out["vol_avg"] = vol_avg
    out["exit_low"] = exit_low
    return out


def generate_signals(df, lookback, atr_n, k_atr, vol_mult, max_hold):
    ind = indicators(df, lookback, atr_n, k_atr, vol_mult, max_hold)

    close = df["close"]
    volume = df["volume"]
    breakout_level = ind["breakout_level"]
    vol_avg = ind["vol_avg"]
    exit_low = ind["exit_low"]

    entry_raw = (close > breakout_level) & (volume > vol_mult * vol_avg)
    entry_raw_vals = entry_raw.to_numpy(copy=True)
    close_vals = close.to_numpy(copy=True)
    exit_low_vals = exit_low.to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            level = exit_low_vals[i]
            channel_exit = (not np.isnan(level)) and (close_vals[i] < level)
            time_exit = bars_since_entry >= max_hold
            if channel_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                continue

        if (not in_position) and entry_raw_vals[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s