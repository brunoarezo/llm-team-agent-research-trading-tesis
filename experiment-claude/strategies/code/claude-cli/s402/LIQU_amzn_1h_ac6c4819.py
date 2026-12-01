import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (8, 24, "int"),
    "close_pos": (0.6, 0.8, "float"),
    "range_mult": (1.2, 2.0, "float"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, lookback, close_pos, range_mult, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    rolling_min_low = low.rolling(lookback).min()
    bar_range = high - low
    avg_range20 = bar_range.rolling(20).mean()

    close_pos_val = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rolling_min_low"] = rolling_min_low
    out["bar_range"] = bar_range
    out["avg_range20"] = avg_range20
    out["close_pos_val"] = close_pos_val
    out["is_sweep_low"] = (low <= rolling_min_low)
    out["range_ratio"] = bar_range / avg_range20.replace(0, np.nan)

    return out


def generate_signals(df, lookback, close_pos, range_mult, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    ind = indicators(df, lookback, close_pos, range_mult, hold_bars)

    is_sweep_low = ind["is_sweep_low"]
    close_pos_val = ind["close_pos_val"]
    range_ratio = ind["range_ratio"]

    entry_cond = (
        is_sweep_low
        & (close_pos_val > close_pos)
        & (range_ratio > range_mult)
    )
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            c = close.iloc[i]
            if c > entry_high or c < entry_low or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                continue

        if not in_position and entry_cond.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_high = high.iloc[i]
            entry_low = low.iloc[i]

    return entries, exits