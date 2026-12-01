import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_sigma": (1.5, 3.5, "float"),
    "n_vol_med": (10, 60, "int"),
    "m_tics": (1.5, 4.0, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, n_vol, k_sigma, n_vol_med, m_tics, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(n_vol).std()

    vol_sma = volume.rolling(n_vol_med).mean()

    drop_threshold = -k_sigma * ret_std
    tick_ratio = volume / vol_sma

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["drop_threshold"] = drop_threshold
    out["vol_sma"] = vol_sma
    out["tick_ratio"] = tick_ratio
    out["capitulation"] = (ret < drop_threshold) & (tick_ratio > m_tics)
    out["prev_bar_close"] = close.shift(2)
    return out


def generate_signals(df, n_vol, k_sigma, n_vol_med, m_tics, hold_max):
    close = df["close"]
    ind = indicators(df, n_vol, k_sigma, n_vol_med, m_tics, hold_max)

    capitulation_prev = ind["capitulation"].shift(1).fillna(False)

    entries = capitulation_prev.copy()
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    target_close = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    close_vals = close.values
    cap_prev_vals = capitulation_prev.values
    prev_bar_close_vals = ind["prev_bar_close"].values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            rebound = (not np.isnan(target_close)) and (close_vals[i] > target_close)
            timeout = bars_held >= hold_max
            if rebound or timeout:
                exits_arr[i] = True
                in_position = False
                target_close = np.nan
                continue

        if not in_position and cap_prev_vals[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            target_close = prev_bar_close_vals[i - 1] if i - 1 >= 0 else np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits