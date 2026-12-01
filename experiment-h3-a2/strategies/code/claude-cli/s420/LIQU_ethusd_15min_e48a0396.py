import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (20, 450, "int"),
    "z_entrada": (1.5, 4.5, "float"),
    "mult_tics": (1.0, 5.0, "float"),
    "hold_max": (2, 40, "int"),
}


def indicators(df, vol_window, z_entrada, mult_tics, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    r = close / close.shift(1) - 1

    sigma = r.rolling(vol_window).std().shift(1)
    v_med = volume.rolling(vol_window).median().shift(1)

    mid_range = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["v_med"] = v_med
    out["mid_range"] = mid_range
    out["drop_threshold"] = -z_entrada * sigma
    out["vol_threshold"] = mult_tics * v_med
    out["lower_half_close"] = (close < mid_range).astype(float)

    return out


def generate_signals(df, vol_window, z_entrada, mult_tics, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, vol_window, z_entrada, mult_tics, hold_max)

    r = ind["r"]
    sigma = ind["sigma"]
    v_med = ind["v_med"]

    cond_drop = r <= (-z_entrada * sigma)
    cond_vol = volume >= (mult_tics * v_med)
    mid_range = (high + low) / 2.0
    cond_lower_half = close < mid_range

    valid = sigma.notna() & v_med.notna()

    signal_bar = cond_drop & cond_vol & cond_lower_half & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    signal_high = np.nan

    signal_arr = signal_bar.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            exit_now = False
            if close_arr[t] > signal_high:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits_arr[t] = True
                in_position = False
                entry_idx = -1
                signal_high = np.nan

        if (not in_position) and t > 0 and signal_arr[t - 1]:
            entries_arr[t] = True
            in_position = True
            entry_idx = t
            signal_high = high_arr[t - 1]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits