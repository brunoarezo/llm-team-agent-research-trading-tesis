import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (24, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "atr_mult": (0.5, 3.0, "float"),
    "max_hold": (6, 60, "int"),
}


def indicators(df, lookback, z_entry, z_exit, atr_mult, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    mean = close.rolling(lookback, min_periods=lookback).mean()
    std = close.rolling(lookback, min_periods=lookback).std(ddof=0)
    zscore = (close - mean) / std.replace(0, np.nan)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["true_range"] = true_range
    out["atr"] = atr
    out["range_ratio"] = true_range / atr.replace(0, np.nan)

    return out


def generate_signals(df, lookback, z_entry, z_exit, atr_mult, max_hold):
    ind = indicators(df, lookback, z_entry, z_exit, atr_mult, max_hold)
    zscore = ind["zscore"]
    range_ratio = ind["range_ratio"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    z_vals = zscore.to_numpy()
    r_vals = range_ratio.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]
        r = r_vals[i]

        if in_position:
            bars_held += 1
            valid_exit_signal = not np.isnan(z) and z >= -z_exit
            if valid_exit_signal or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if not np.isnan(z) and not np.isnan(r):
                if z < -z_entry and r > atr_mult:
                    entries_arr[i] = True
                    in_position = True
                    bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits