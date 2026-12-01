import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "lookback_corto": (2, 10, "int"),
    "disloc_ratio": (1.2, 4.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, lookback_corto, disloc_ratio, max_hold):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    mean_r = r.rolling(window=lookback, min_periods=lookback).mean()
    std_r = r.rolling(window=lookback, min_periods=lookback).std()
    std_r_safe = std_r.replace(0.0, np.nan)
    z = (r - mean_r) / std_r_safe

    ret_a = log_a - log_a.shift(lookback_corto)
    ret_b = log_b - log_b.shift(lookback_corto)

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()
    max_ret = pd.Series(np.maximum(abs_ret_a.values, abs_ret_b.values), index=idx)
    min_ret = pd.Series(np.minimum(abs_ret_a.values, abs_ret_b.values), index=idx)
    asym_ok = max_ret > (disloc_ratio * min_ret)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["max_ret"] = max_ret
    out["min_ret"] = min_ret
    out["asym_ok"] = asym_ok
    return out


def generate_signals(df_a, df_b, lookback, entry_z, lookback_corto, disloc_ratio, max_hold):
    ind = indicators(df_a, df_b, lookback, entry_z, lookback_corto, disloc_ratio, max_hold)
    idx = ind.index
    n = len(idx)

    z_vals = ind["z"].values
    asym_vals = ind["asym_ok"].values

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    exit_thresh = 0.25
    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        asymi = bool(asym_vals[i]) if not pd.isna(asym_vals[i]) else False

        if state == 0:
            if zi < -entry_z and asymi:
                entries_long[i] = True
                state = 1
                entry_bar = i
            elif zi > entry_z and asymi:
                entries_short[i] = True
                state = -1
                entry_bar = i
        elif state == 1:
            held = i - entry_bar
            if abs(zi) < exit_thresh or held >= max_hold:
                exits_long[i] = True
                state = 0
                entry_bar = -1
        elif state == -1:
            held = i - entry_bar
            if abs(zi) < exit_thresh or held >= max_hold:
                exits_short[i] = True
                state = 0
                entry_bar = -1

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short