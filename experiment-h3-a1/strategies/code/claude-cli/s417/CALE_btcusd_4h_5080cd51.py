import pandas as pd
import numpy as np

PARAM_SPACE = {
    "weekend_bars": (4, 14, "int"),
    "weak_thresh": (0.003, 0.03, "float"),
    "hold_bars": (2, 20, "int"),
    "take": (0.015, 0.06, "float"),
}


def indicators(df, weekend_bars, weak_thresh, hold_bars, take):
    close = df["close"]
    ret1 = close.pct_change()

    weekend_ret = ret1.rolling(window=weekend_bars).sum()

    is_monday = (df.index.dayofweek == 0).astype(int)
    is_monday = pd.Series(is_monday, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["weekend_ret"] = weekend_ret
    out["is_monday"] = is_monday
    return out


def generate_signals(df, weekend_bars, weak_thresh, hold_bars, take):
    close = df["close"]
    ret1 = close.pct_change()
    weekend_ret = ret1.rolling(window=weekend_bars).sum()
    is_monday = pd.Series(df.index.dayofweek == 0, index=df.index)

    weekend_ret_prev = weekend_ret.shift(1)
    is_monday_prev = is_monday.shift(1).fillna(False).astype(bool)

    weak_condition = weekend_ret_prev < -weak_thresh

    entries = (is_monday_prev & weak_condition).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values

    for idx in entry_idx:
        entry_price = close_vals[idx]
        exit_idx = None
        max_check = min(idx + hold_bars, n - 1)
        for j in range(idx + 1, max_check + 1):
            cum_ret = (close_vals[j] / entry_price) - 1.0
            if cum_ret >= take:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = max_check
        if exit_idx < n:
            exits.iloc[exit_idx] = True

    return entries, exits