import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 80, "int"),
    "k": (1.4, 3.0, "float"),
    "hold_bars": (2, 8, "int"),
    "target_frac": (0.25, 0.85, "float"),
}


def indicators(df, n, k, hold_bars, target_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    avg_rng = rng.rolling(n, min_periods=n).mean()

    rng_prev = rng.shift(1)
    avg_rng_prev = avg_rng.shift(1)
    close_prev = close.shift(1)
    low_prev = low.shift(1)
    volume_prev = volume.shift(1)

    excep_range = rng_prev > (k * avg_rng_prev)
    recovered_half = close_prev > (low_prev + 0.5 * rng_prev)
    vol_contraction = volume < volume_prev

    target_level = close + target_frac * rng_prev

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["avg_rng"] = avg_rng
    out["rng_prev"] = rng_prev
    out["avg_rng_prev"] = avg_rng_prev
    out["close_prev"] = close_prev
    out["low_prev"] = low_prev
    out["volume_prev"] = volume_prev
    out["excep_range"] = excep_range.astype(float)
    out["recovered_half"] = recovered_half.astype(float)
    out["vol_contraction"] = vol_contraction.astype(float)
    out["target_level"] = target_level

    return out


def generate_signals(df, n, k, hold_bars, target_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    avg_rng = rng.rolling(n, min_periods=n).mean()

    rng_prev = rng.shift(1)
    avg_rng_prev = avg_rng.shift(1)
    close_prev = close.shift(1)
    low_prev = low.shift(1)
    volume_prev = volume.shift(1)

    excep_range = rng_prev > (k * avg_rng_prev)
    recovered_half = close_prev > (low_prev + 0.5 * rng_prev)
    vol_contraction = volume < volume_prev

    entries = (excep_range & recovered_half & vol_contraction).fillna(False)

    n_bars = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    low_prev_arr = low_prev.to_numpy()
    rng_prev_arr = rng_prev.to_numpy()

    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    invalidation_level = np.nan
    target_level = np.nan

    for i in range(n_bars):
        if in_position:
            bars_since_entry = i - entry_idx
            hit_target = (not np.isnan(target_level)) and (close_arr[i] > target_level)
            hit_invalid = (not np.isnan(invalidation_level)) and (close_arr[i] < invalidation_level)
            time_out = bars_since_entry >= hold_bars

            if hit_target or hit_invalid or time_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                invalidation_level = np.nan
                target_level = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_close = close_arr[i]
            invalidation_level = low_prev_arr[i]
            target_level = entry_close + target_frac * rng_prev_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits