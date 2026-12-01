import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.5, 3.5, "float"),
    "atr_lookback": (24, 240, "int"),
    "close_frac": (0.15, 0.6, "float"),
    "hold_bars": (1, 16, "int"),
}


def indicators(df, range_mult, atr_lookback, close_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    median_range = bar_range.rolling(window=int(atr_lookback), min_periods=int(atr_lookback)).median()

    range_ratio = bar_range / median_range

    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["midpoint"] = midpoint
    return out


def generate_signals(df, range_mult, atr_lookback, close_frac, hold_bars):
    ind = indicators(df, range_mult, atr_lookback, close_frac, hold_bars)
    close = df["close"]

    range_ratio = ind["range_ratio"]
    close_position = ind["close_position"]
    midpoint = ind["midpoint"]

    is_outlier_bar = range_ratio > range_mult
    closed_low_in_range = close_position <= close_frac
    closed_down = close < close.shift(1)

    entry_signal = (is_outlier_bar & closed_low_in_range & closed_down).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    signal_midpoint = np.nan

    close_vals = close.values
    midpoint_vals = midpoint.values
    entry_signal_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                signal_midpoint = midpoint_vals[i]
        else:
            bars_held = i - entry_idx
            if close_vals[i] > signal_midpoint or bars_held >= int(hold_bars):
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                signal_midpoint = np.nan

    return entries, exits