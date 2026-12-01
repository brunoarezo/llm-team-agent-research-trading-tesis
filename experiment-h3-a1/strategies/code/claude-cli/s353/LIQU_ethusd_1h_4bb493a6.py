import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_caida": (3, 24, "int"),
    "k_sigma": (1.5, 5.0, "float"),
    "vol_window": (60, 480, "int"),
    "hold_max": (6, 120, "int"),
}


def indicators(df, n_caida, k_sigma, vol_window, hold_max):
    close = df["close"]
    log_close = np.log(close)

    ret_1 = log_close.diff()
    sigma = ret_1.rolling(vol_window, min_periods=vol_window).std()

    ret_n = log_close - log_close.shift(n_caida)
    threshold = -k_sigma * sigma * math.sqrt(n_caida)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["sigma"] = sigma
    out["threshold"] = threshold
    out["close_shift_n"] = close.shift(n_caida)
    out["drawdown_zscore"] = ret_n / (sigma * math.sqrt(n_caida))
    return out


def generate_signals(df, n_caida, k_sigma, vol_window, hold_max):
    close = df["close"]
    ind = indicators(df, n_caida, k_sigma, vol_window, hold_max)

    ret_n = ind["ret_n"]
    threshold = ind["threshold"]
    close_shift_n = ind["close_shift_n"]

    raw_entry = (ret_n < threshold) & ret_n.notna() & threshold.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    recovery_level = np.nan

    raw_entry_arr = raw_entry.to_numpy()
    close_arr = close.to_numpy()
    close_shift_n_arr = close_shift_n.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            if close_arr[i] > recovery_level or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                recovery_level = np.nan
        else:
            if raw_entry_arr[i] and not np.isnan(close_shift_n_arr[i]):
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
                recovery_level = close_shift_n_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits