import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ref": (10, 60, "int"),
    "vol_mult": (1.5, 5.0, "float"),
    "k_ret": (0.5, 3.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n_ref, vol_mult, k_ret, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    vol_mean = volume.rolling(n_ref).mean()
    vol_ratio = volume / vol_mean

    ret_std = ret.rolling(n_ref).std()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    out["ret_std"] = ret_std
    out["ret_zscore"] = ret / ret_std
    out["bar_range"] = high - low
    out["close_pos"] = close_pos
    out["open"] = open_
    out["high"] = high
    out["low"] = low
    out["close"] = close
    return out


def generate_signals(df, n_ref, vol_mult, k_ret, hold_max):
    ind = indicators(df, n_ref, vol_mult, k_ret, hold_max)

    vol_ratio = ind["vol_ratio"]
    ret = ind["ret"]
    ret_std = ind["ret_std"]
    close_pos = ind["close_pos"]

    cond_vol = vol_ratio > vol_mult
    cond_ret = ret < (-k_ret * ret_std)
    cond_close = close_pos <= 0.25

    entries = (cond_vol & cond_ret & cond_close).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    low = df["low"].values
    entry_idx = np.where(entries.values)[0]

    for i in entry_idx:
        entry_low = low[i]
        entry_high = high[i]
        target = entry_low + 0.5 * (entry_high - entry_low)

        exit_pos = None
        end = min(i + hold_max, n - 1)
        for j in range(i + 1, end + 1):
            if high[j] >= target:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits