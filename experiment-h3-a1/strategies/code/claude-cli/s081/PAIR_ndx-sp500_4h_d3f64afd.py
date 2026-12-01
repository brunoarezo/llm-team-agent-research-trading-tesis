import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_n": (10, 60, "int"),
    "sd_n": (20, 120, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ret_n, sd_n, k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    d = r - r.shift(ret_n)
    sd_d = d.rolling(sd_n).std()

    upper = k * sd_d
    lower = -k * sd_d

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["d"] = d
    out["sd_d"] = sd_d
    out["upper"] = upper
    out["lower"] = lower
    return out


def generate_signals(df_a, df_b, ret_n, sd_n, k, hold_max):
    ind = indicators(df_a, df_b, ret_n, sd_n, k, hold_max)
    d = ind["d"]
    upper = ind["upper"]
    lower = ind["lower"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = d.notna() & upper.notna() & lower.notna()

    d_vals = d.values
    upper_vals = upper.values
    lower_vals = lower.values
    valid_vals = valid.values

    prev_d = np.nan

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            prev_d = d_vals[i]
            continue

        cur_d = d_vals[i]
        cur_upper = upper_vals[i]
        cur_lower = lower_vals[i]

        if position == 0:
            if cur_d < cur_lower:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif cur_d > cur_upper:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            crossed_zero = (
                not np.isnan(prev_d) and prev_d < 0 and cur_d >= 0
            )
            if crossed_zero or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            crossed_zero = (
                not np.isnan(prev_d) and prev_d > 0 and cur_d <= 0
            )
            if crossed_zero or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        prev_d = cur_d

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short