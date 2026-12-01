import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 80, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "z_exit": (-1.0, 0.5, "float"),
    "range_mult": (1.1, 2.2, "float"),
    "atr_stop_mult": (1.5, 4.0, "float"),
}


def indicators(df, n, z_entry, z_exit, range_mult, atr_stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std()
    z = (close - sma) / std.replace(0, np.nan)

    bar_range = high - low
    avg_range = bar_range.rolling(n, min_periods=n).mean()
    range_ratio = bar_range / avg_range.replace(0, np.nan)

    avg_volume = volume.rolling(n, min_periods=n).mean()
    volume_ratio = volume / avg_volume.replace(0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["volume_ratio"] = volume_ratio
    out["atr14"] = atr14
    return out


def generate_signals(df, n, z_entry, z_exit, range_mult, atr_stop_mult):
    ind = indicators(df, n, z_entry, z_exit, range_mult, atr_stop_mult)
    close = df["close"]

    z = ind["z"]
    range_ratio = ind["range_ratio"]
    volume_ratio = ind["volume_ratio"]
    atr14 = ind["atr14"]

    valid = z.notna() & range_ratio.notna() & volume_ratio.notna() & atr14.notna()

    entries = (
        (z < -z_entry)
        & (range_ratio > range_mult)
        & (volume_ratio > 1.3)
        & valid
    ).fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    entries_arr = entries.to_numpy()
    z_arr = z.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr14.to_numpy()

    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if in_position:
            bars_held = i - entry_idx
            stop_price = entry_price - atr_stop_mult * entry_atr
            hit_stop = (
                not math.isnan(stop_price) and close_arr[i] <= stop_price
            )
            hit_target = (not math.isnan(z_arr[i])) and z_arr[i] >= z_exit
            hit_timeout = bars_held >= 24

            if hit_stop or hit_target or hit_timeout:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries & (~exits)

    return entries, exits