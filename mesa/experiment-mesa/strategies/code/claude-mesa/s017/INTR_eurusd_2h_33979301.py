import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_eu": (2, 8, "int"),
    "k_sigma": (0.1, 1.5, "float"),
    "w_sigma": (20, 300, "int"),
    "hold": (2, 5, "int"),
}


def indicators(df, w_eu, k_sigma, w_sigma, hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    eu_ret = close / close.shift(w_eu) - 1.0

    sigma_bar = log_ret.rolling(window=w_sigma, min_periods=w_sigma).std()
    threshold = -k_sigma * sigma_bar * math.sqrt(w_eu)

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["eu_ret"] = eu_ret
    out["sigma_bar"] = sigma_bar
    out["threshold"] = threshold
    out["hour"] = hour
    return out


def generate_signals(df, w_eu, k_sigma, w_sigma, hold):
    ind = indicators(df, w_eu, k_sigma, w_sigma, hold)

    hour = ind["hour"]
    is_entry_hour = hour == 14

    condition = ind["eu_ret"] < ind["threshold"]

    entries = (is_entry_hour & condition).fillna(False)

    n = len(df)
    exit_idx = np.full(n, -1, dtype=np.int64)
    entry_positions = np.flatnonzero(entries.values)
    target_positions = entry_positions + hold
    valid = target_positions < n
    exit_idx[target_positions[valid]] = 1

    exits = pd.Series(exit_idx == 1, index=df.index)

    return entries, exits