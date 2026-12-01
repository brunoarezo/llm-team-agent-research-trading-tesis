import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 250, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_bars": (4, 60, "int"),
    "vol_cap": (0.8, 2.0, "float"),
}


def indicators(df, n, z_entry, z_exit, hold_bars, vol_cap):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std(ddof=0)
    z = (close - sma) / std.replace(0.0, np.nan)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    n_short = max(int(n // 4), 1)
    atr_short = tr.rolling(n_short, min_periods=n_short).mean()
    atr_long = tr.rolling(n, min_periods=n).mean()
    vol_ratio = atr_short / atr_long.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n, z_entry, z_exit, hold_bars, vol_cap):
    ind = indicators(df, n, z_entry, z_exit, hold_bars, vol_cap)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    valid = z.notna() & vol_ratio.notna()

    raw_entry = (z < -z_entry) & (vol_ratio < vol_cap) & valid
    raw_exit_signal = (z > -z_exit) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = raw_entry.to_numpy()
    exit_vals = raw_exit_signal.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_vals[i] or bars_in_position >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits