import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_n": (2, 10, "int"),
    "drop_k": (0.8, 3.0, "float"),
    "vol_window": (10, 40, "int"),
    "contract_k": (0.5, 1.2, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, drop_n, drop_k, vol_window, contract_k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_window).std()

    cum_ret_n = close.pct_change(drop_n)

    bar_range = high - low
    avg_range = bar_range.rolling(vol_window).mean()

    sma_vol_window = close.rolling(vol_window).mean()

    close_above_low = close - low

    drop_threshold = -drop_k * ret_std

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["cum_ret_n"] = cum_ret_n
    out["drop_threshold"] = drop_threshold
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["contract_threshold"] = contract_k * avg_range
    out["sma_vol_window"] = sma_vol_window
    out["close_above_low"] = close_above_low
    return out


def generate_signals(df, drop_n, drop_k, vol_window, contract_k, hold_bars):
    ind = indicators(df, drop_n, drop_k, vol_window, contract_k, hold_bars)
    close = df["close"]

    cond_drop = ind["cum_ret_n"] < ind["drop_threshold"]
    cond_contraction = ind["bar_range"] < ind["contract_threshold"]
    cond_not_low = ind["close_above_low"] > 0

    valid = ind["ret_std"].notna() & ind["avg_range"].notna() & ind["sma_vol_window"].notna()

    entries = cond_drop & cond_contraction & cond_not_low & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_vals = ind["sma_vol_window"].to_numpy()

    active_until = -1
    for i in entry_idx:
        if i <= active_until:
            continue
        exit_i = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if not np.isnan(sma_vals[j]) and close_vals[j] > sma_vals[j]:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_j
        exits.iloc[exit_i] = True
        active_until = exit_i

    return entries, exits