import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "close_pos": (0.2, 0.6, "float"),
    "max_hold": (2, 20, "int"),
}


def indicators(df, atr_n, range_mult, close_pos, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_mean = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_mean_prev"] = atr_mean
    out["bar_range"] = high - low
    out["range_ratio"] = (high - low) / atr_mean
    out["close_position"] = close_position
    out["midpoint"] = midpoint
    out["prev_close"] = prev_close
    return out


def generate_signals(df, atr_n, range_mult, close_pos, max_hold):
    ind = indicators(df, atr_n, range_mult, close_pos, max_hold)

    expanded_range = ind["range_ratio"] > range_mult
    lower_third_close = ind["close_position"] < close_pos
    lower_than_prev = df["close"] < ind["prev_close"]

    entries = (
        expanded_range.fillna(False)
        & lower_third_close.fillna(False)
        & lower_than_prev.fillna(False)
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    midpoint = ind["midpoint"].values
    entries_arr = entries.values

    active_entry_idx = None
    for i in range(n):
        if active_entry_idx is not None:
            bars_held = i - active_entry_idx
            target = midpoint[active_entry_idx]
            if close[i] > target or bars_held >= max_hold:
                exits.iloc[i] = True
                active_entry_idx = None

        if entries_arr[i] and active_entry_idx is None:
            active_entry_idx = i

    return entries, exits