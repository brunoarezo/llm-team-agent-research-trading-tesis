import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 40, "int"),
    "std_n": (20, 150, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, std_n, k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = close_a / close_a.shift(lookback) - 1
    r_b = close_b / close_b.shift(lookback) - 1

    d = r_a - r_b
    d_std = d.rolling(std_n).std().shift(1)

    upper = k * d_std
    lower = -k * d_std

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["d_std"] = d_std
    out["upper"] = upper
    out["lower"] = lower
    return out


def generate_signals(df_a, df_b, lookback, std_n, k, hold_max):
    ind = indicators(df_a, df_b, lookback, std_n, k, hold_max)
    d = ind["d"]
    upper = ind["upper"]
    lower = ind["lower"]

    valid = d.notna() & upper.notna() & lower.notna()

    long_entry_raw = valid & (d < lower)
    short_entry_raw = valid & (d > upper)

    d_prev = d.shift(1)
    cross_zero = valid & d_prev.notna() & (
        ((d_prev < 0) & (d >= 0)) | ((d_prev > 0) & (d <= 0))
    )

    n = len(df_a)
    index = df_a.index

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    long_entry_arr = long_entry_raw.values
    short_entry_arr = short_entry_raw.values
    cross_zero_arr = cross_zero.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if long_entry_arr[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif short_entry_arr[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        else:
            bars_in_pos += 1
            do_exit = cross_zero_arr[i] or bars_in_pos >= hold_max
            if do_exit:
                if position == 1:
                    xl[i] = True
                else:
                    xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=index)
    exits_long = pd.Series(xl, index=index)
    entries_short = pd.Series(es, index=index)
    exits_short = pd.Series(xs, index=index)

    return entries_long, exits_long, entries_short, exits_short