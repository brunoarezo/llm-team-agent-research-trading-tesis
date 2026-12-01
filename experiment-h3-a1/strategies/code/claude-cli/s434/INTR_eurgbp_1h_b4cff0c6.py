import pandas as pd
import numpy as np

PARAM_SPACE = {
    "window_start": (10, 18, "int"),
    "push_mult": (1.2, 3.0, "float"),
    "range_lookback": (30, 150, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, window_start, push_mult, range_lookback, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    median_range = bar_range.rolling(range_lookback, min_periods=range_lookback).median()
    range_ratio = bar_range / median_range

    bar_mid = (high + low) / 2.0
    # posición del cierre dentro de su propio rango (0 = low, 1 = high)
    close_pos = (close - low) / bar_range.replace(0.0, np.nan)

    hour = df.index.hour
    window_end = window_start + 3
    in_window = (hour >= window_start) & (hour < window_end)

    bearish = close < open_
    lower_third = close_pos <= (1.0 / 3.0)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["bar_mid"] = bar_mid
    out["in_window"] = in_window
    out["bearish"] = bearish
    out["lower_third"] = lower_third

    return out


def generate_signals(df, window_start, push_mult, range_lookback, hold_bars):
    ind = indicators(df, window_start, push_mult, range_lookback, hold_bars)

    entries = (
        ind["in_window"]
        & ind["bearish"]
        & ind["lower_third"]
        & (ind["range_ratio"] > push_mult)
        & ind["range_ratio"].notna()
        & ind["close_pos"].notna()
    ).fillna(False)

    close = df["close"]
    n = len(df)
    entries_arr = entries.to_numpy()
    bar_mid_arr = ind["bar_mid"].to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if entries_arr[i]:
            entry_mid = bar_mid_arr[i]
            exit_idx = None
            # buscar reversión temprana en las hold_bars barras siguientes
            for j in range(i + 1, min(i + 1 + hold_bars, n)):
                if close_arr[j] > entry_mid:
                    exit_idx = j
                    break
            if exit_idx is None:
                exit_idx = min(i + hold_bars, n - 1)
            exits_arr[exit_idx] = True
            i += 1
        else:
            i += 1

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits