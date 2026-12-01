import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (10, 60, "int"),
    "range_mult": (1.3, 3.5, "float"),
    "hold_max": (3, 24, "int"),
    "stop_mult": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df, range_n, range_mult, hold_max, stop_mult, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    median_range = bar_range.rolling(range_n).median()

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    prev_close = close.shift(1)

    prev_close_shift = close.shift(1)
    prev_high_shift = high.shift(1)
    prev_low_shift = low.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close_shift).abs(),
            (low - prev_close_shift).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["range_ratio"] = bar_range / median_range.replace(0, np.nan)
    out["close_pos"] = close_pos
    out["prev_close"] = prev_close
    out["atr"] = atr
    out["midpoint"] = midpoint

    return out


def generate_signals(df, range_n, range_mult, hold_max, stop_mult, atr_n):
    ind = indicators(df, range_n, range_mult, hold_max, stop_mult, atr_n)

    close = df["close"]
    low = df["low"]

    is_expansion = ind["bar_range"] > (range_mult * ind["median_range"])
    is_lower_third = ind["close_pos"] <= (1.0 / 3.0)
    is_down_close = close < ind["prev_close"]

    entry_signal = (is_expansion & is_lower_third & is_down_close).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = close.values
    low_vals = low.values
    midpoint_vals = ind["midpoint"].values
    atr_vals = ind["atr"].values
    signal_low_vals = low.values
    signal_vals = entry_signal.values

    in_position = False
    bars_in_pos = 0
    signal_midpoint = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                signal_midpoint = midpoint_vals[i]
                atr_i = atr_vals[i]
                if np.isnan(atr_i):
                    atr_i = 0.0
                stop_level = signal_low_vals[i] - stop_mult * atr_i
        else:
            bars_in_pos += 1
            exit_now = False

            if close_vals[i] > signal_midpoint:
                exit_now = True
            elif bars_in_pos >= hold_max:
                exit_now = True
            elif close_vals[i] < stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                signal_midpoint = np.nan
                stop_level = np.nan

    return entries, exits