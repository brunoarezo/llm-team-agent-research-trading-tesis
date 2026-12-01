import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "recovery_frac": (0.3, 0.7, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "vol_window": (10, 30, "int"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, lookback, recovery_frac, vol_mult, vol_window, hold_max):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    min_prev = low.shift(1).rolling(window=lookback, min_periods=lookback).min()
    sweep = low < min_prev
    recovered = close > min_prev

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng
    upper_half = close_pos > recovery_frac

    vol_ma = volume.rolling(window=vol_window, min_periods=vol_window).mean()
    vol_ratio = volume / vol_ma
    vol_spike = vol_ratio > vol_mult

    out = pd.DataFrame(index=df.index)
    out["min_prev"] = min_prev
    out["sweep"] = sweep.astype(float)
    out["recovered"] = recovered.astype(float)
    out["close_pos"] = close_pos
    out["upper_half"] = upper_half.astype(float)
    out["vol_ratio"] = vol_ratio
    out["vol_spike"] = vol_spike.astype(float)

    return out


def generate_signals(df, lookback, recovery_frac, vol_mult, vol_window, hold_max):
    ind = indicators(df, lookback, recovery_frac, vol_mult, vol_window, hold_max)

    valid = ind["min_prev"].notna() & ind["vol_ratio"].notna()
    entry_condition = (
        (ind["sweep"] > 0)
        & (ind["recovered"] > 0)
        & (ind["upper_half"] > 0)
        & (ind["vol_spike"] > 0)
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    entry_cond_arr = entry_condition.to_numpy()

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    bars_since_entry = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        if in_position:
            bars_since_entry += 1
            hit_target = close[t] > entry_high
            hit_invalid = close[t] < entry_low
            hit_time = bars_since_entry >= hold_max

            if hit_target or hit_invalid or hit_time:
                exits_arr[t] = True
                in_position = False
                entry_idx = -1
                bars_since_entry = 0
                continue

        if (not in_position) and entry_cond_arr[t]:
            entries_arr[t] = True
            in_position = True
            entry_idx = t
            entry_high = high[t]
            entry_low = low[t]
            bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits