import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "k_drop": (0.5, 3.0, "float"),
    "tick_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_window, k_drop, tick_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(vol_window).std()

    vol_mean = volume.rolling(vol_window).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["vol_mean"] = vol_mean
    out["volume_ratio"] = volume / vol_mean
    out["close_pos"] = close_pos
    out["drop_threshold"] = -k_drop * sigma
    return out


def generate_signals(df, vol_window, k_drop, tick_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, vol_window, k_drop, tick_mult, hold_max)
    log_ret = ind["log_ret"]
    sigma = ind["sigma"]
    volume_ratio = ind["volume_ratio"]
    close_pos = ind["close_pos"]

    cond_drop = log_ret < (-k_drop * sigma)
    cond_tick = volume_ratio > tick_mult
    cond_absorb = close_pos > 0.66

    valid = sigma.notna() & ind["vol_mean"].notna() & (high > low)

    entries = cond_drop & cond_tick & cond_absorb & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    sigma_arr = sigma.to_numpy()

    for i in entry_idx:
        entry_high = high_arr[i]
        entry_low = low_arr[i]
        entry_sigma = sigma_arr[i]
        if np.isnan(entry_sigma):
            entry_sigma = 0.0
        stop_level = entry_low - 0.5 * entry_sigma

        exit_pos = None
        last_j = min(i + hold_max, n - 1)
        for j in range(i + 1, n):
            if close_arr[j] > entry_high:
                exit_pos = j
                break
            if close_arr[j] < stop_level:
                exit_pos = j
                break
            if j >= last_j:
                exit_pos = j
                break
        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    return entries, exits