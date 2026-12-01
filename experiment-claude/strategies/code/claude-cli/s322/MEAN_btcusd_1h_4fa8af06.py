import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "break_n": (5, 30, "int"),
    "act_z_min": (0.5, 3.5, "float"),
    "close_pos_min": (0.5, 0.9, "float"),
    "rango_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, break_n, act_z_min, close_pos_min, rango_mult, hold_max):
    eps = 1e-9

    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low

    prev_low_min = low.shift(1).rolling(break_n, min_periods=break_n).min()
    swept_low = low < prev_low_min

    vol_mean = volume.shift(1).rolling(break_n, min_periods=break_n).mean()
    vol_std = volume.shift(1).rolling(break_n, min_periods=break_n).std()
    act_z = (volume - vol_mean) / (vol_std + eps)

    close_pos = (close - low) / (rng + eps)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.shift(1).rolling(break_n, min_periods=break_n).mean()

    wide_range = rng > (rango_mult * atr)

    prev_close_max = close.shift(1).rolling(break_n, min_periods=break_n).max()

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["act_z"] = act_z
    out["close_pos"] = close_pos
    out["atr"] = atr
    out["swept_low"] = swept_low.astype(float)
    out["wide_range"] = wide_range.astype(float)
    out["prev_close_max"] = prev_close_max
    out["prev_low_min"] = prev_low_min

    return out


def generate_signals(df, break_n, act_z_min, close_pos_min, rango_mult, hold_max):
    ind = indicators(df, break_n, act_z_min, close_pos_min, rango_mult, hold_max)

    event = (
        ind["swept_low"].astype(bool)
        & (ind["act_z"] > act_z_min)
        & (ind["close_pos"] > close_pos_min)
        & ind["wide_range"].astype(bool)
    )

    entries = event.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    low = df["low"]
    prev_close_max = ind["prev_close_max"]

    entry_idx = np.where(entries.to_numpy())[0]

    in_position = False
    pos_end = -1
    stop_level = np.nan
    target_level = np.nan

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    pcm_arr = prev_close_max.to_numpy()
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_bar = i
                stop_level = low_arr[i]
                target_level = pcm_arr[i]
                bars_held = 0
            i += 1
            continue

        bars_held += 1

        hit_target = (not np.isnan(target_level)) and (close_arr[i] > target_level)
        hit_stop = close_arr[i] < stop_level
        hit_time = bars_held >= hold_max

        if hit_target or hit_stop or hit_time:
            exits_arr[i] = True
            in_position = False

        i += 1

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits