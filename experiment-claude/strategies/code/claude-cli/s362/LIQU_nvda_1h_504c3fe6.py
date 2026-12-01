import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos_max": (0.05, 0.40, "float"),
    "vol_mult": (1.3, 3.5, "float"),
    "vol_lookback": (10, 40, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, close_pos_max, vol_mult, vol_lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    vol_avg = volume.rolling(vol_lookback, min_periods=vol_lookback).mean()
    vol_ratio = volume / vol_avg.replace(0, np.nan)

    bar_return = close.pct_change()

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["vol_ratio"] = vol_ratio
    out["bar_return"] = bar_return
    out["high"] = high
    return out


def generate_signals(df, close_pos_max, vol_mult, vol_lookback, hold_max):
    ind = indicators(df, close_pos_max, vol_mult, vol_lookback, hold_max)

    close_pos = ind["close_pos"]
    vol_ratio = ind["vol_ratio"]
    bar_return = ind["bar_return"]
    high = ind["high"]
    close = df["close"]

    entries_raw = (
        (close_pos < close_pos_max)
        & (vol_ratio > vol_mult)
        & (bar_return < 0)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close.iloc[i] > entry_high or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                continue

        if not in_position and entries_raw.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_high = high.iloc[i]

    return entries, exits