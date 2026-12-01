import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_range": (1.2, 3.5, "float"),
    "atr_len": (10, 60, "int"),
    "mom_len": (4, 30, "int"),
    "hold_bars": (4, 24, "int"),
    "trail_atr": (1.0, 3.5, "float"),
}


def indicators(df, k_range, atr_len, mom_len, hold_bars, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    rng_safe = bar_range.replace(0, np.nan)
    close_pos = (close - low) / rng_safe

    mom = close - close.shift(mom_len)

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "mom": mom,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_range, atr_len, mom_len, hold_bars, trail_atr):
    ind = indicators(df, k_range, atr_len, mom_len, hold_bars, trail_atr)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_expansion = ind["range_ratio"] > k_range
    close_in_upper_third = ind["close_pos"] > 0.66
    upward_momentum = ind["mom"] > 0

    entries = (range_expansion & close_in_upper_third & upward_momentum).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    highest_since_entry = -np.inf

    atr_vals = ind["atr"].values
    close_vals = close.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            highest_since_entry = max(highest_since_entry, close_vals[i])
            atr_i = atr_vals[i]
            trail_stop = (
                highest_since_entry - trail_atr * atr_i
                if not np.isnan(atr_i)
                else -np.inf
            )
            bars_held = i - entry_idx
            if bars_held >= hold_bars or close_vals[i] < trail_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_since_entry = -np.inf
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            highest_since_entry = close_vals[i]

    return entries, exits