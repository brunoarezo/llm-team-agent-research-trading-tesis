import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (3, 12, "int"),
    "n_vol": (20, 120, "int"),
    "k_sig": (1.5, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_ret, n_vol, k_sig, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_n = close.pct_change(n_ret)
    bar_ret = close.pct_change(1)
    vol_n = bar_ret.rolling(n_vol).std()
    threshold = -k_sig * vol_n

    rng = high - low
    median_rng = rng.rolling(n_vol).median()

    prior_high = high.rolling(n_ret).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol_n"] = vol_n
    out["threshold"] = threshold
    out["range"] = rng
    out["median_range"] = median_rng
    out["prior_high"] = prior_high
    return out


def generate_signals(df, n_ret, n_vol, k_sig, hold_max):
    ind = indicators(df, n_ret, n_vol, k_sig, hold_max)

    cond_drop = ind["ret_n"] < ind["threshold"]
    cond_range = ind["range"] > ind["median_range"]

    valid = ind["vol_n"].notna() & ind["median_range"].notna() & ind["ret_n"].notna()

    entries = cond_drop & cond_range & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    prior_high_vals = ind["prior_high"].to_numpy()

    last_forced_exit_pos = -1
    for i in entry_idx:
        if i <= last_forced_exit_pos:
            continue
        target = prior_high_vals[i]
        exit_pos = None
        limit = min(i + hold_max, n - 1)
        for j in range(i + 1, limit + 1):
            if not np.isnan(target) and close_vals[j] > target:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True
        last_forced_exit_pos = exit_pos

    return entries, exits