import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_bars": (5, 40, "int"),
    "pos_in": (0.05, 0.4, "float"),
    "act_mult": (1.0, 2.5, "float"),
    "vol_window": (20, 150, "int"),
    "hold_bars": (2, 25, "int"),
}


def indicators(df, look_bars, pos_in, act_mult, vol_window, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    roll_high = high.rolling(look_bars, min_periods=look_bars).max()
    roll_low = low.rolling(look_bars, min_periods=look_bars).min()
    rng = roll_high - roll_low

    pos = (close - roll_low) / rng.replace(0, np.nan)

    ret_window = close / close.shift(look_bars) - 1.0

    vol_mean = volume.rolling(vol_window, min_periods=vol_window).mean()
    vol_ratio = volume / vol_mean.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["pos"] = pos
    out["ret_window"] = ret_window
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, look_bars, pos_in, act_mult, vol_window, hold_bars):
    ind = indicators(df, look_bars, pos_in, act_mult, vol_window, hold_bars)

    pos = ind["pos"]
    ret_window = ind["ret_window"]
    vol_ratio = ind["vol_ratio"]

    cond_pos = pos < pos_in
    cond_ret = ret_window < 0
    cond_act = vol_ratio > act_mult

    entries = (cond_pos & cond_ret & cond_act).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_arr = np.zeros(len(df), dtype=bool)
    n = len(df)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exit_arr[j] = True
        else:
            exit_arr[n - 1] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits