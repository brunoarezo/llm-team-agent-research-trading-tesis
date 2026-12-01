import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_med": (10, 60, "int"),
    "k_rng": (1.2, 3.0, "float"),
    "t_max": (0.3, 0.9, "float"),
    "close_q": (0.1, 0.4, "float"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, n_med, k_rng, t_max, close_q, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low)
    rng_rel = rng / close

    vol_med = volume.rolling(n_med, min_periods=n_med).median()
    tic_rel = volume / vol_med

    rng_med = rng_rel.rolling(n_med, min_periods=n_med).median()

    range_span = (high - low).replace(0, np.nan)
    close_pos = (close - low) / range_span

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["rng_rel"] = rng_rel
    out["rng_med"] = rng_med
    out["tic_rel"] = tic_rel
    out["close_pos"] = close_pos
    out["midpoint"] = midpoint
    return out


def generate_signals(df, n_med, k_rng, t_max, close_q, hold_max):
    ind = indicators(df, n_med, k_rng, t_max, close_q, hold_max)

    close_pos = ind["close_pos"]
    rng_rel = ind["rng_rel"]
    rng_med = ind["rng_med"]
    tic_rel = ind["tic_rel"]
    midpoint = ind["midpoint"]
    close = df["close"]

    valid = rng_med.notna() & tic_rel.notna() & close_pos.notna()

    entry_signal = (
        valid
        & (close_pos < close_q)
        & (rng_rel > k_rng * rng_med)
        & (tic_rel < t_max)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    signal_midpoint = np.nan

    entry_arr = entry_signal.to_numpy()
    close_arr = close.to_numpy()
    midpoint_arr = midpoint.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                signal_midpoint = midpoint_arr[i]
        else:
            bars_held += 1
            hit_target = (not np.isnan(signal_midpoint)) and (close_arr[i] > signal_midpoint)
            timed_out = bars_held >= hold_max
            if hit_target or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                signal_midpoint = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits