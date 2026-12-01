import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (4, 30, "int"),
    "L": (50, 260, "int"),
    "hold": (15, 80, "int"),
    "atr_mult": (2.0, 6.0, "float"),
}


def _hour(idx):
    try:
        return idx.hour
    except AttributeError:
        return pd.DatetimeIndex(idx).hour


def indicators(df, m, L, hold, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    L_eff = max(L, 9 * m)

    med_b1 = np.full(n, np.nan)
    med_b2 = np.full(n, np.nan)
    med_b3 = np.full(n, np.nan)
    old_third_max = np.full(n, np.nan)
    atr100 = np.full(n, np.nan)

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_series = tr.rolling(window=100, min_periods=100).mean()
    atr100 = atr_series.to_numpy()

    third_len = L_eff // 3

    for t in range(n):
        # B3 = t-m+1 .. t ; B2 = t-2m+1 .. t-m ; B1 = t-3m+1 .. t-2m
        if t - 3 * m + 1 < 0:
            continue
        b3 = close_vals[t - m + 1: t + 1]
        b2 = close_vals[t - 2 * m + 1: t - m + 1]
        b1 = close_vals[t - 3 * m + 1: t - 2 * m + 1]
        med_b3[t] = np.median(b3)
        med_b2[t] = np.median(b2)
        med_b1[t] = np.median(b1)

        start_L = t - L_eff
        if start_L < 0:
            continue
        old_start = start_L
        old_end = start_L + third_len
        if old_end <= old_start or old_end > t:
            continue
        old_third_max[t] = np.max(close_vals[old_start:old_end])

    ind = pd.DataFrame({
        "median_b1": med_b1,
        "median_b2": med_b2,
        "median_b3": med_b3,
        "old_third_max": old_third_max,
        "atr100": atr100,
    }, index=df.index)

    return ind


def generate_signals(df, m, L, hold, atr_mult):
    close = df["close"]
    n = len(df)

    ind = indicators(df, m, L, hold, atr_mult)

    close_vals = close.to_numpy()
    med_b1 = ind["median_b1"].to_numpy()
    med_b2 = ind["median_b2"].to_numpy()
    med_b3 = ind["median_b3"].to_numpy()
    old_third_max = ind["old_third_max"].to_numpy()
    atr_vals = ind["atr100"].to_numpy()

    hours = _hour(df.index)
    hours = np.asarray(hours)

    max_hold_cap = 80
    hold_eff = min(hold, max_hold_cap)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    ladder_ok = (med_b3 > med_b2) & (med_b2 > med_b1)
    breakout_ok = close_vals > old_third_max
    valid = ~np.isnan(med_b1) & ~np.isnan(med_b2) & ~np.isnan(med_b3) & ~np.isnan(old_third_max)

    raw_signal = valid & ladder_ok & breakout_ok

    not_midnight = hours != 0

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for t in range(n):
        if not in_position:
            if raw_signal[t] and not_midnight[t] and not np.isnan(atr_vals[t]):
                entries[t] = True
                in_position = True
                entry_idx = t
                entry_price = close_vals[t]
                entry_atr = atr_vals[t]
        else:
            held = t - entry_idx
            stop_level = entry_price - atr_mult * entry_atr
            hit_time_stop = held >= hold_eff
            hit_price_stop = close_vals[t] < stop_level

            should_exit = hit_time_stop or hit_price_stop

            if should_exit:
                if hours[t] == 0:
                    # postpone to close of next 04:00 bar; just skip this bar,
                    # re-check next bar(s) until exit condition still holds
                    # and hour != 0
                    continue
                exits[t] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s