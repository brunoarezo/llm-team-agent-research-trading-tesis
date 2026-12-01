import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "tick_mult": (1.2, 3.5, "float"),
    "hold_bars": (4, 40, "int"),
    "close_pos": (0.5, 0.85, "float"),
}


def indicators(df, lookback, tick_mult, hold_bars, close_pos):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    prior_low = low.shift(1).rolling(lookback).min()
    prior_high = high.shift(1).rolling(lookback).max()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    vol_avg = volume.shift(1).rolling(40).mean()
    vol_ratio = volume / vol_avg

    sweep_break = low < prior_low
    sweep_recover = close > prior_low

    out = pd.DataFrame(index=df.index)
    out["prior_low"] = prior_low
    out["prior_high"] = prior_high
    out["close_position"] = close_position
    out["vol_ratio"] = vol_ratio
    out["sweep_break"] = sweep_break.astype(float)
    out["sweep_recover"] = sweep_recover.astype(float)

    return out


def generate_signals(df, lookback, tick_mult, hold_bars, close_pos):
    ind = indicators(df, lookback, tick_mult, hold_bars, close_pos)

    entries = (
        ind["sweep_break"].astype(bool)
        & ind["sweep_recover"].astype(bool)
        & (ind["close_position"] > close_pos)
        & (ind["vol_ratio"] > tick_mult)
        & ind["prior_low"].notna()
        & ind["vol_ratio"].notna()
    )

    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    prior_high = ind["prior_high"].values

    entry_indices = np.flatnonzero(entries.values)

    for start in entry_indices:
        entry_low = low[start]
        target_high = prior_high[start]

        if np.isnan(target_high):
            continue

        exit_idx = None
        max_j = min(start + hold_bars, n - 1)

        for j in range(start + 1, max_j + 1):
            if close[j] > target_high:
                exit_idx = j
                break
            if close[j] < entry_low:
                exit_idx = j
                break

        if exit_idx is None:
            exit_idx = max_j

        exits.iloc[exit_idx] = True

    return entries, exits