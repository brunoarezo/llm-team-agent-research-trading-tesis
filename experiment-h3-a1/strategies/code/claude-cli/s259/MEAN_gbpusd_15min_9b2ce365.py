import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "exp_mult": (1.2, 3.0, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, n, k, exp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=n, min_periods=n).mean()
    std = close.rolling(window=n, min_periods=n).std()
    lower_band = sma - k * std

    bar_range = high - low
    avg_range = bar_range.rolling(window=n, min_periods=n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = bar_range / avg_range
    return out


def generate_signals(df, n, k, exp_mult, hold_max):
    close = df["close"]
    ind = indicators(df, n, k, exp_mult, hold_max)

    below_band = close < ind["lower_band"]
    range_expanded = ind["bar_range"] > (exp_mult * ind["avg_range"])

    raw_signal = below_band & range_expanded
    raw_signal = raw_signal.fillna(False)

    entries = raw_signal.shift(1).fillna(False)

    valid = ind["sma"].notna()
    entries = entries & valid

    cross_above = close > ind["sma"]
    cross_above = cross_above.fillna(False)

    n_rows = len(df)
    entries_arr = entries.to_numpy()
    cross_arr = cross_above.to_numpy()

    exits_arr = np.zeros(n_rows, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n_rows):
        if in_position:
            bars_held += 1
            if cross_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits