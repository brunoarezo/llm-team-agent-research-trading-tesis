import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (15, 60, "int"),
    "n_base": (120, 500, "int"),
    "k_exp": (1.2, 2.5, "float"),
    "k_out": (0.85, 1.15, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, n_corta, n_base, k_exp, k_out, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv_corta = log_ret.rolling(window=n_corta, min_periods=n_corta).std()
    rv_base = rv_corta.rolling(window=n_base, min_periods=n_base).median()

    ratio = rv_corta / rv_base
    rv_corta_prev = rv_corta.shift(1)
    rv_peaked = rv_corta <= rv_corta_prev

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv_corta"] = rv_corta
    out["rv_base"] = rv_base
    out["ratio"] = ratio
    out["rv_corta_prev"] = rv_corta_prev
    out["rv_peaked"] = rv_peaked
    return out


def generate_signals(df, n_corta, n_base, k_exp, k_out, hold_max):
    ind = indicators(df, n_corta, n_base, k_exp, k_out, hold_max)
    ratio = ind["ratio"]
    rv_peaked = ind["rv_peaked"]

    valid = ratio.notna() & rv_peaked.notna()

    entry_cond = (ratio > k_exp) & rv_peaked & valid
    exit_cond_ratio = (ratio < k_out) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_arr = entry_cond.to_numpy()
    exit_ratio_arr = exit_cond_ratio.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_ratio_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits