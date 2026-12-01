import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n_ret": (2, 20, "int"),
    "vol_n": (10, 60, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "exit_n": (5, 50, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df, n_ret, vol_n, k_sigma, exit_n, hold_max):
    close = df["close"]

    log_ret_1 = np.log(close / close.shift(1))
    r_n = np.log(close / close.shift(n_ret))
    sigma_1 = log_ret_1.rolling(vol_n, min_periods=vol_n).std()
    sigma_n = sigma_1 * math.sqrt(n_ret)
    threshold = -k_sigma * sigma_n
    rolling_min_3 = close.rolling(3, min_periods=1).min()
    sma_exit = close.rolling(exit_n, min_periods=exit_n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret_1"] = log_ret_1
    out["r_n"] = r_n
    out["sigma_n"] = sigma_n
    out["threshold"] = threshold
    out["rolling_min_3"] = rolling_min_3
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, n_ret, vol_n, k_sigma, exit_n, hold_max):
    ind = indicators(df, n_ret, vol_n, k_sigma, exit_n, hold_max)
    close = df["close"]

    raw_entry = (ind["r_n"] < ind["threshold"]) & (close > ind["rolling_min_3"])

    n = len(df)
    close_vals = close.to_numpy(copy=True)
    sma_vals = ind["sma_exit"].to_numpy(copy=True)
    raw_entry_vals = raw_entry.to_numpy(copy=True)

    entries = [False] * n
    exits = [False] * n

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            sma_val = sma_vals[i]
            sma_ok = (not np.isnan(sma_val)) and (close_vals[i] > sma_val)
            if sma_ok or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if bool(raw_entry_vals[i]):
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s