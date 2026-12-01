import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sweep_n": (15, 60, "int"),
    "wick_frac": (0.4, 0.9, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "vol_ma": (20, 80, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, sweep_n, wick_frac, vol_mult, vol_ma, hold_max):
    eps = 1e-9

    min_prev = df["low"].shift(1).rolling(sweep_n).min()
    max_prev = df["high"].shift(1).rolling(sweep_n).max()

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / (rng + eps)

    vol_avg_prev = df["volume"].shift(1).rolling(vol_ma).mean()
    vol_ratio = df["volume"] / (vol_avg_prev + eps)

    sweep_broken = df["low"] < min_prev
    reabsorbed = df["close"] > min_prev

    out = pd.DataFrame(index=df.index)
    out["min_prev"] = min_prev
    out["max_prev"] = max_prev
    out["close_pos"] = close_pos
    out["vol_ratio"] = vol_ratio
    out["sweep_broken"] = sweep_broken.astype(float)
    out["reabsorbed"] = reabsorbed.astype(float)

    return out


def generate_signals(df, sweep_n, wick_frac, vol_mult, vol_ma, hold_max):
    eps = 1e-9
    ind = indicators(df, sweep_n, wick_frac, vol_mult, vol_ma, hold_max)

    min_prev = ind["min_prev"]
    max_prev = ind["max_prev"]
    close_pos = ind["close_pos"]
    vol_ratio = ind["vol_ratio"]

    cond_sweep = df["low"] < min_prev
    cond_reabsorb = df["close"] > min_prev
    cond_wick = close_pos > wick_frac
    cond_vol = vol_ratio > vol_mult

    signal_bar = cond_sweep & cond_reabsorb & cond_wick & cond_vol
    signal_bar = signal_bar.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    high = df["high"].values
    signal_arr = signal_bar.values
    max_prev_arr = max_prev.values
    min_prev_arr = min_prev.values

    in_position = False
    entry_idx = -1
    target_max = np.nan
    stop_low = np.nan
    bars_held = 0

    for t in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if not math.isnan(target_max) and close[t] > target_max:
                exit_now = True
            if not math.isnan(stop_low) and close[t] < stop_low:
                exit_now = True
            if bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[t] = True
                in_position = False
                target_max = np.nan
                stop_low = np.nan
                bars_held = 0

        if (not in_position) and signal_arr[t]:
            entry_t = t + 1
            if entry_t < n:
                entries.iloc[entry_t] = True
                in_position = True
                target_max = max_prev_arr[t]
                stop_low = low[t]
                bars_held = 0

    return entries, exits