import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k_entry": (1.0, 3.5, "float"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, k_entry, atr_n, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    lower_band = ma - k_entry * std

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["true_range"] = true_range
    out["atr"] = atr
    out["panic_ratio"] = true_range / atr
    out["dist_to_ma"] = close - ma
    return out


def generate_signals(df, ma_n, k_entry, atr_n, atr_mult, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, k_entry, atr_n, atr_mult, hold_max)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    true_range = ind["true_range"]
    atr = ind["atr"]

    panic_break = close < lower_band
    range_expansion = true_range > atr_mult * atr

    raw_entry = panic_break & range_expansion & ma.notna() & atr.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = raw_entry.to_numpy()
    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            normalized = (not np.isnan(ma_vals[i])) and close_vals[i] > ma_vals[i]
            timed_out = bars_in_trade >= hold_max
            if normalized or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits