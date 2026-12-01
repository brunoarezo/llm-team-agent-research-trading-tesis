import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (10, 60, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, range_n, range_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    avg_range = bar_range.rolling(range_n).mean().shift(1)

    bar_return = close - close.shift(1)

    range_pos = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["bar_return"] = bar_return
    out["range_pos"] = range_pos
    out["range_ratio"] = bar_range / avg_range

    return out


def generate_signals(df, range_n, range_mult, close_pos, hold_bars):
    ind = indicators(df, range_n, range_mult, close_pos, hold_bars)

    expansion = ind["bar_range"] > (range_mult * ind["avg_range"])
    bearish = ind["bar_return"] < 0
    reclaimed_close = ind["range_pos"] > close_pos

    entries = (expansion & bearish & reclaimed_close).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high_arr = df["high"].values
    close_arr = df["close"].values
    entry_idx = np.flatnonzero(entries.values)

    in_position = False
    position_entry_i = -1
    entry_high = np.nan

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                position_entry_i = i
                entry_high = high_arr[i]
        else:
            bars_held = i - position_entry_i
            if close_arr[i] > entry_high or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                # allow re-entry evaluation on this same bar's entry signal
                if i in entry_set:
                    in_position = True
                    position_entry_i = i
                    entry_high = high_arr[i]

    return entries, exits