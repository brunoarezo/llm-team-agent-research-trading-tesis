import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 80, "int"),
    "exp_mult": (1.3, 3.5, "float"),
    "close_pos": (0.1, 0.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_lookback, exp_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = high - low
    avg_rng = rng.rolling(vol_lookback, min_periods=vol_lookback).mean()
    ratio = rng / avg_rng

    denom = (high - low).replace(0, np.nan)
    close_position = (close - low) / denom
    close_position = close_position.fillna(0.5)

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_rng
    out["ratio"] = ratio
    out["close_position"] = close_position
    out["midpoint"] = midpoint
    out["bearish_bar"] = (close < open_).astype(int)

    return out


def generate_signals(df, vol_lookback, exp_mult, close_pos, hold_bars):
    ind = indicators(df, vol_lookback, exp_mult, close_pos, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    ratio = ind["ratio"]
    close_position = ind["close_position"]
    midpoint = ind["midpoint"]

    raw_entry = (
        (ratio > exp_mult)
        & (close_position < close_pos)
        & (close < open_)
    )
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_midpoint = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_midpoint = midpoint.iloc[i]
        else:
            bars_held = i - entry_idx
            recovered = close.iloc[i] > entry_midpoint
            timed_out = bars_held >= hold_bars
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_midpoint = np.nan

    return entries, exits