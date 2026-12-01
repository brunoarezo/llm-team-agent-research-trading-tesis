import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "drop_k": (1.0, 4.0, "float"),
    "vol_n": (5, 30, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, atr_n, drop_k, vol_n, vol_mult, hold_max):
    open_ = df["open"]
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - open_
    drop_threshold = -drop_k * atr
    is_capitulation = bar_return < drop_threshold

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_avg
    is_high_volume = volume > (vol_mult * vol_avg)

    capitulation_bar = is_capitulation & is_high_volume

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["drop_threshold"] = drop_threshold
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["capitulation_bar"] = capitulation_bar.astype(float)
    return out


def generate_signals(df, atr_n, drop_k, vol_n, vol_mult, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_n, drop_k, vol_n, vol_mult, hold_max)
    capitulation_prev = ind["capitulation_bar"].shift(1).fillna(0).astype(bool)

    recovery_confirmed = (close > open_) & (close > close.shift(1))

    trigger = capitulation_prev & recovery_confirmed

    cap_high = high.shift(1)
    cap_low = low.shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_high = np.nan
    invalidation_low = np.nan

    trigger_arr = trigger.to_numpy()
    close_arr = close.to_numpy()
    cap_high_arr = cap_high.to_numpy()
    cap_low_arr = cap_low.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] > target_high
            hit_invalid = close_arr[i] < invalidation_low
            hit_time = bars_held >= hold_max
            if hit_target or hit_invalid or hit_time:
                exits_arr[i] = True
                in_position = False
                target_high = np.nan
                invalidation_low = np.nan
        else:
            if trigger_arr[i]:
                if i + 1 < n:
                    entries_arr[i + 1] = True
                    in_position = True
                    entry_idx = i + 1
                    target_high = cap_high_arr[i]
                    invalidation_low = cap_low_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits