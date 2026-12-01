import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (6, 40, "int"),
    "reclaim_frac": (0.35, 0.9, "float"),
    "atr_mult": (0.5, 2.5, "float"),
    "max_hold": (3, 20, "int"),
}


def indicators(df, lookback, reclaim_frac, atr_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_low_min = low.shift(1).rolling(window=lookback, min_periods=lookback).min()
    prev_high_max = high.shift(1).rolling(window=lookback, min_periods=lookback).max()

    bar_range = (high - low).replace(0, np.nan)
    reclaim_pos = (close - low) / bar_range

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_low_min"] = prev_low_min
    out["prev_high_max"] = prev_high_max
    out["bar_range"] = bar_range
    out["reclaim_pos"] = reclaim_pos
    out["atr"] = atr
    out["range_vs_atr"] = bar_range / atr.replace(0, np.nan)
    return out


def generate_signals(df, lookback, reclaim_frac, atr_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, lookback, reclaim_frac, atr_mult, max_hold)
    prev_low_min = ind["prev_low_min"]
    prev_high_max = ind["prev_high_max"]
    reclaim_pos = ind["reclaim_pos"]
    atr = ind["atr"]
    bar_range = ind["bar_range"]

    swept_below = low < prev_low_min
    reclaimed_above_prev_low = close > prev_low_min
    reclaimed_into_upper_range = reclaim_pos > reclaim_frac
    big_enough_bar = bar_range > (atr_mult * atr)

    valid = prev_low_min.notna() & atr.notna() & bar_range.notna()

    entry_signal = (
        swept_below
        & reclaimed_above_prev_low
        & reclaimed_into_upper_range
        & big_enough_bar
        & valid
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan
    stop_level = np.nan

    close_vals = close.values
    low_vals = low.values
    high_vals = high.values
    entry_sig_vals = entry_signal.values
    prev_high_max_vals = prev_high_max.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if close_vals[i] > target_level:
                exit_now = True
            elif close_vals[i] < stop_level:
                exit_now = True
            elif bars_held >= max_hold:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                stop_level = np.nan
            continue

        if entry_sig_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            target_level = prev_high_max_vals[i]
            stop_level = low_vals[i]

    return entries, exits