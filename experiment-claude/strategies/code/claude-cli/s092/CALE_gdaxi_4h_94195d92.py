import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_short": (5, 30, "int"),
    "ma_long": (25, 80, "int"),
    "max_gap": (0.005, 0.05, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, ma_short, ma_long, max_gap, hold_bars):
    close = df["close"]

    sma_short = close.rolling(ma_short).mean().shift(1)
    sma_long = close.rolling(ma_long).mean().shift(1)

    rel_gap = (sma_short - sma_long) / sma_long

    close_prev = close.shift(1)
    below_short_ma = (close_prev < sma_short).astype(float)

    is_thursday = (df.index.dayofweek == 3).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_short"] = sma_short
    out["sma_long"] = sma_long
    out["rel_gap"] = rel_gap
    out["close_prev"] = close_prev
    out["below_short_ma"] = below_short_ma
    out["is_thursday"] = is_thursday

    return out


def generate_signals(df, ma_short, ma_long, max_gap, hold_bars):
    close = df["close"]
    n = len(df)

    ind = indicators(df, ma_short, ma_long, max_gap, hold_bars)
    sma_short = ind["sma_short"]
    rel_gap = ind["rel_gap"]

    is_thursday = df.index.dayofweek == 3
    prev_weekday = pd.Series(df.index.dayofweek, index=df.index).shift(1)
    first_bar_of_thursday = is_thursday & (prev_weekday != 3)

    close_prev = close.shift(1)

    weakness = close_prev < sma_short
    not_broken = rel_gap.between(-max_gap, 0.0)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid_entry = first_bar_of_thursday & weakness & not_broken & sma_short.notna() & rel_gap.notna()

    entries = valid_entry.fillna(False)

    entry_indices = np.where(entries.values)[0]

    close_vals = close.values
    sma_short_vals = sma_short.values

    for idx in entry_indices:
        exit_idx = None
        max_idx = min(idx + hold_bars, n - 1)
        for j in range(idx + 1, max_idx + 1):
            if not np.isnan(sma_short_vals[j]) and close_vals[j] >= sma_short_vals[j]:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = max_idx
        if exit_idx > idx:
            exits.iloc[exit_idx] = True

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits