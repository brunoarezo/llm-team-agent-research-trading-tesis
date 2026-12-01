import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rv_fast_win": (4, 24, "int"),
    "rv_slow_win": (36, 132, "int"),
    "calm_ratio": (0.5, 0.95, "float"),
    "shock_lookback": (4, 30, "int"),
    "max_hold": (8, 40, "int"),
}


def indicators(df, rv_fast_win, rv_slow_win, calm_ratio, shock_lookback, max_hold):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv_fast = log_ret.rolling(rv_fast_win).std()
    rv_slow = log_ret.rolling(rv_slow_win).std()

    # Use only data closed up to the previous bar.
    rv_fast_prev = rv_fast.shift(1)
    rv_slow_prev = rv_slow.shift(1)

    ratio = rv_fast_prev / rv_slow_prev.replace(0, np.nan)

    # Whether a shock occurred in any of the previous shock_lookback bars
    # (ratio exceeding the expansion threshold), using only past ratio values.
    expand_threshold = 1.0 / calm_ratio
    shock_flag = (ratio > expand_threshold).astype(float)
    shock_recent = shock_flag.rolling(shock_lookback).max()

    close_vs_past = close - close.shift(rv_slow_win)

    out = pd.DataFrame(index=df.index)
    out["rv_fast"] = rv_fast
    out["rv_slow"] = rv_slow
    out["ratio"] = ratio
    out["shock_recent"] = shock_recent
    out["close_vs_past"] = close_vs_past

    return out


def generate_signals(df, rv_fast_win, rv_slow_win, calm_ratio, shock_lookback, max_hold):
    ind = indicators(
        df,
        rv_fast_win=rv_fast_win,
        rv_slow_win=rv_slow_win,
        calm_ratio=calm_ratio,
        shock_lookback=shock_lookback,
        max_hold=max_hold,
    )

    ratio = ind["ratio"]
    shock_recent = ind["shock_recent"]
    close_vs_past = ind["close_vs_past"]

    expand_threshold = 1.0 / calm_ratio

    calm_now = ratio < calm_ratio
    had_shock = shock_recent > 0
    not_free_fall = close_vs_past > 0

    entry_cond = (calm_now & had_shock & not_free_fall).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    expand_cond = (ratio > expand_threshold).fillna(False).to_numpy()
    entry_cond_arr = entry_cond.to_numpy()

    in_position = False
    bars_held = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if expand_cond[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits