import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (10, 50, "int"),
    "k_band": (1.0, 3.5, "float"),
    "mult_tr": (0.8, 2.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_ma, k_band, mult_tr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(n_ma).mean()
    sd = close.rolling(n_ma).std()

    lower_band = ma - k_band * sd

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    avg_tr = true_range.rolling(n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["true_range"] = true_range
    out["avg_tr"] = avg_tr
    out["tr_ratio"] = true_range / avg_tr
    return out


def generate_signals(df, n_ma, k_band, mult_tr, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, k_band, mult_tr, hold_max)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    true_range = ind["true_range"]
    avg_tr = ind["avg_tr"]

    panic_close = close < lower_band
    panic_range = true_range > mult_tr * avg_tr

    valid = ma.notna() & lower_band.notna() & avg_tr.notna()

    entries = panic_close & panic_range & valid
    entries = entries.fillna(False)

    cross_up = (close > ma) & valid
    cross_up = cross_up.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    cross_up_arr = cross_up.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if cross_up_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits