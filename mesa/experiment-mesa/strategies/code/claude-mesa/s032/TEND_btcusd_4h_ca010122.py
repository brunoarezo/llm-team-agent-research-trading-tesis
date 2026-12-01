import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "v_mult": (1.15, 2.0, "float"),
    "hold_max": (3, 10, "int"),
}


def _broker_hour(index):
    return index.hour


def indicators(df, n, v_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    hour = pd.Series(_broker_hour(df.index), index=df.index)
    operable = hour != 0

    median_close = close.rolling(window=n, min_periods=n).median()
    median_close_prev = median_close.shift(1)
    min_close = close.rolling(window=n, min_periods=n).min()

    above_median_now = close > median_close_prev
    above_median_prev = close.shift(1) > median_close_prev.shift(1)

    fresh_reconquest = above_median_now & (~above_median_prev)

    # Volume ratification: volume vs median of last 20 bars sharing the same
    # broker hour, all closed strictly before t.
    vol_norm = pd.Series(np.nan, index=df.index)
    hour_vals = hour.values
    vol_vals = volume.values
    n_bars = len(df)

    # group bar positions by hour, keep running history per hour
    hour_history = {}
    vol_norm_arr = np.full(n_bars, np.nan)
    for i in range(n_bars):
        h = hour_vals[i]
        hist = hour_history.get(h)
        if hist is None:
            hist = []
            hour_history[h] = hist
        if len(hist) >= 20:
            window = hist[-20:]
            vol_norm_arr[i] = np.median(window)
        hist.append(vol_vals[i])

    vol_norm = pd.Series(vol_norm_arr, index=df.index)
    volume_ratified = volume > (v_mult * vol_norm)

    out = pd.DataFrame(index=df.index)
    out["median_close_prev"] = median_close_prev
    out["min_close_window"] = min_close
    out["above_median_now"] = above_median_now.astype(float)
    out["above_median_prev"] = above_median_prev.astype(float)
    out["fresh_reconquest"] = fresh_reconquest.astype(float)
    out["vol_norm"] = vol_norm
    out["volume_ratified"] = volume_ratified.astype(float)
    out["operable"] = operable.astype(float)
    return out


def generate_signals(df, n, v_mult, hold_max):
    close = df["close"]
    ind = indicators(df, n, v_mult, hold_max)

    operable = ind["operable"].astype(bool)
    fresh_reconquest = ind["fresh_reconquest"].astype(bool)
    volume_ratified = ind["volume_ratified"].astype(bool)
    min_close_window = ind["min_close_window"]

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    close_vals = close.values
    operable_vals = operable.values
    fresh_vals = fresh_reconquest.values
    vol_ok_vals = volume_ratified.values
    min_close_vals = min_close_window.values

    in_position = False
    entry_bar = -1
    hold_count = 0
    frozen_min_close = np.nan
    rearm_remaining = 0  # number of operable bars left before new entry allowed

    for i in range(n_bars):
        if not in_position:
            # decrease rearm counter only on operable bars
            if operable_vals[i] and rearm_remaining > 0:
                rearm_remaining -= 1

            can_entry = (
                operable_vals[i]
                and rearm_remaining == 0
                and fresh_vals[i]
                and vol_ok_vals[i]
                and not np.isnan(min_close_vals[i])
            )
            if can_entry:
                entries[i] = True
                in_position = True
                entry_bar = i
                hold_count = 0
                frozen_min_close = min_close_vals[i]
        else:
            if operable_vals[i]:
                hold_count += 1
                hit_hold_max = hold_count >= hold_max
                hit_stop = (
                    not np.isnan(frozen_min_close)
                    and close_vals[i] < frozen_min_close
                )
                if hit_hold_max or hit_stop:
                    exits[i] = True
                    in_position = False
                    rearm_remaining = 3

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s