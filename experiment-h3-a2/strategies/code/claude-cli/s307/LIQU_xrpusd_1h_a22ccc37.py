import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_vol, k_sigma, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    ret_std = ret.rolling(window=n_vol, min_periods=n_vol).std()
    vol_mean = volume.rolling(window=n_vol, min_periods=n_vol).mean()

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    threshold = -k_sigma * ret_std
    vol_ratio = volume / vol_mean

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["threshold"] = threshold
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["signal_high"] = high

    return out


def generate_signals(df, n_vol, k_sigma, vol_mult, hold_max):
    ind = indicators(df, n_vol, k_sigma, vol_mult, hold_max)

    cascade_return = ind["ret"] < ind["threshold"]
    cascade_volume = ind["vol_ratio"] > vol_mult
    lower_third = ind["close_pos"] < (1.0 / 3.0)

    valid = ind["ret_std"].notna() & ind["vol_ratio"].notna() & ind["close_pos"].notna()

    entries = cascade_return & cascade_volume & lower_third & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    signal_high = ind["signal_high"]

    in_position = False
    entry_idx = -1
    entry_signal_high = np.nan

    entries_pos = np.where(entries.values)[0]
    entries_set = set(entries_pos.tolist())

    for i in range(n):
        if not in_position:
            if i in entries_set:
                in_position = True
                entry_idx = i
                entry_signal_high = signal_high.iloc[i]
        else:
            bars_held = i - entry_idx
            hit_target = close.iloc[i] > entry_signal_high
            timed_out = bars_held >= hold_max
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_signal_high = np.nan

    return entries, exits