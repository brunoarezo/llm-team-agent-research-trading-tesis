import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 100, "int"),
    "hold_bars": (2, 25, "int"),
    "target_frac": (0.1, 1.5, "float"),
}


def indicators(df, lookback, hold_bars, target_frac):
    prev_low = df["low"].shift(1).rolling(lookback).min()
    prev_high = df["high"].shift(1).rolling(lookback).max()
    prev_range = prev_high - prev_low
    target_level = prev_low + target_frac * prev_range

    out = pd.DataFrame(index=df.index)
    out["prev_low"] = prev_low
    out["prev_high"] = prev_high
    out["prev_range"] = prev_range
    out["target_level"] = target_level
    out["sweep_rejected"] = (
        (df["low"] < prev_low) & (df["close"] > prev_low) & (df["close"] > df["open"])
    )
    return out


def generate_signals(df, lookback, hold_bars, target_frac):
    ind = indicators(df, lookback, hold_bars, target_frac)

    entries = ind["sweep_rejected"].fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_low = np.full(n, np.nan)
    target_level = ind["target_level"].to_numpy()
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    entry_idx = -1
    stop_low = np.nan
    target = np.nan

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                stop_low = low[i]
                target = target_level[i]
        else:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(target)) and (close[i] >= target)
            hit_time = bars_held >= hold_bars
            hit_stop = close[i] < stop_low
            if hit_target or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                stop_low = np.nan
                target = np.nan

    return entries, exits