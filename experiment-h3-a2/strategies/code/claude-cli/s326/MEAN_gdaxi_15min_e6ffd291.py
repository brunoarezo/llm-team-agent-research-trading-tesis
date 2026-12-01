import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rng_mult": (1.3, 3.5, "float"),
    "tic_frac": (0.4, 0.95, "float"),
    "retrace": (0.3, 1.2, "float"),
    "hold_bars": (2, 20, "int"),
    "lookback": (10, 40, "int"),
}


def indicators(df, rng_mult, tic_frac, retrace, hold_bars, lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    avg_range = bar_range.rolling(lookback, min_periods=lookback).mean()
    avg_vol = volume.rolling(lookback, min_periods=lookback).mean()

    range_ratio = bar_range / avg_range
    vol_ratio = volume / avg_vol

    safe_range = bar_range.replace(0.0, np.nan)
    close_pos = (close - low) / safe_range

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["avg_vol"] = avg_vol
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    return out


def generate_signals(df, rng_mult, tic_frac, retrace, hold_bars, lookback):
    ind = indicators(df, rng_mult, tic_frac, retrace, hold_bars, lookback)

    range_ratio = ind["range_ratio"]
    vol_ratio = ind["vol_ratio"]
    close_pos = ind["close_pos"]
    bar_range = ind["bar_range"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dates = df.index.normalize()

    trigger_prev = (
        (range_ratio > rng_mult)
        & (vol_ratio < tic_frac)
        & (close_pos < (1.0 / 3.0))
    ).shift(1).fillna(False)

    valid = trigger_prev & range_ratio.shift(1).notna() & vol_ratio.shift(1).notna() & close_pos.shift(1).notna()

    trig_range_prev = bar_range.shift(1)

    close_arr = df["close"].to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_price = np.nan

    dates_arr = dates.to_numpy()
    valid_arr = valid.to_numpy()
    trig_range_arr = trig_range_prev.to_numpy()

    for i in range(n):
        last_bar_of_session = (i == n - 1) or (dates_arr[i] != dates_arr[i + 1])

        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] >= target_price
            time_out = bars_held >= hold_bars
            if hit_target or time_out or last_bar_of_session:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                target_price = np.nan
            continue

        if last_bar_of_session:
            continue

        if valid_arr[i] and not np.isnan(trig_range_arr[i]):
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            target_price = entry_price + retrace * trig_range_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits