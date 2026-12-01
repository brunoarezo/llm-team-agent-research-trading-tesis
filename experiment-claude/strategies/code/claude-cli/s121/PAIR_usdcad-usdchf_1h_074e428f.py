import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "acc_n": (3, 24, "int"),
    "z_n": (20, 200, "int"),
    "z_thr": (1.0, 3.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, acc_n, z_n, z_thr, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    acc_a = log_ret_a.rolling(window=acc_n, min_periods=acc_n).sum()
    acc_b = log_ret_b.rolling(window=acc_n, min_periods=acc_n).sum()

    spread = acc_a - acc_b

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["acc_a"] = acc_a
    out["acc_b"] = acc_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, acc_n, z_n, z_thr, max_hold):
    ind = indicators(df_a, df_b, acc_n, z_n, z_thr, max_hold)
    z = ind["zscore"]

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    raw_entry_long = (z < -z_thr) & z.notna()
    raw_entry_short = (z > z_thr) & z.notna()

    cross_up = (z_prev < 0) & (z >= 0) & z.notna() & z_prev.notna()
    cross_down = (z_prev > 0) & (z <= 0) & z.notna() & z_prev.notna()

    position = 0
    bars_in_pos = 0

    z_vals = z.values
    z_prev_vals = z_prev.values
    entry_long_vals = raw_entry_long.values
    entry_short_vals = raw_entry_short.values
    cross_up_vals = cross_up.values
    cross_down_vals = cross_down.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if entry_long_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif entry_short_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if cross_up_vals[i] or bars_in_pos >= max_hold:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if cross_down_vals[i] or bars_in_pos >= max_hold:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short