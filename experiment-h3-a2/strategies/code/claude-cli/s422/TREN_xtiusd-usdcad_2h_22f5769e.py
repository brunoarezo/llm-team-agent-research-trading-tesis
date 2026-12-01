import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_fast": (5, 40, "int"),
    "ma_slow": (50, 220, "int"),
    "slope_lookback": (5, 50, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ma_fast, ma_slow, slope_lookback, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    spread = np.log(close_a) - np.log(close_b)

    ma_fast_s = spread.rolling(window=ma_fast, min_periods=ma_fast).mean()
    ma_slow_s = spread.rolling(window=ma_slow, min_periods=ma_slow).mean()

    slope_slow = ma_slow_s - ma_slow_s.shift(slope_lookback)

    above_slow = spread > ma_slow_s
    fast_above_slow = ma_fast_s > ma_slow_s

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["ma_fast"] = ma_fast_s
    out["ma_slow"] = ma_slow_s
    out["slope_slow"] = slope_slow
    out["above_slow"] = above_slow
    out["fast_above_slow"] = fast_above_slow

    return out


def generate_signals(df_a, df_b, ma_fast, ma_slow, slope_lookback, hold_max):
    ind = indicators(df_a, df_b, ma_fast, ma_slow, slope_lookback, hold_max)

    spread = ind["spread"]
    ma_fast_s = ind["ma_fast"]
    ma_slow_s = ind["ma_slow"]
    slope_slow = ind["slope_slow"]

    valid = spread.notna() & ma_fast_s.notna() & ma_slow_s.notna() & slope_slow.notna()

    long_cond = valid & (spread > ma_slow_s) & (ma_fast_s > ma_slow_s) & (slope_slow > 0)
    short_cond = valid & (spread < ma_slow_s) & (ma_fast_s < ma_slow_s) & (slope_slow < 0)

    fast_prev = ma_fast_s.shift(1)
    slow_prev = ma_slow_s.shift(1)

    cross_down = valid & (ma_fast_s < ma_slow_s) & (fast_prev >= slow_prev)
    cross_up = valid & (ma_fast_s > ma_slow_s) & (fast_prev <= slow_prev)

    n = len(spread)
    entries_long = pd.Series(False, index=spread.index)
    exits_long = pd.Series(False, index=spread.index)
    entries_short = pd.Series(False, index=spread.index)
    exits_short = pd.Series(False, index=spread.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    long_cond_arr = long_cond.values
    short_cond_arr = short_cond.values
    cross_down_arr = cross_down.values
    cross_up_arr = cross_up.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_long:
            bars_in_pos += 1
            if cross_down_arr[i] or bars_in_pos >= hold_max:
                xl[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if cross_up_arr[i] or bars_in_pos >= hold_max:
                xs[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if long_cond_arr[i]:
                el[i] = True
                in_long = True
                bars_in_pos = 0
            elif short_cond_arr[i]:
                es[i] = True
                in_short = True
                bars_in_pos = 0

    entries_long = pd.Series(el, index=spread.index)
    exits_long = pd.Series(xl, index=spread.index)
    entries_short = pd.Series(es, index=spread.index)
    exits_short = pd.Series(xs, index=spread.index)

    return entries_long, exits_long, entries_short, exits_short