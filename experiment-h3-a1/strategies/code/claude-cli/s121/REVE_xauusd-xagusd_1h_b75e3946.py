import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "look_n": (5, 30, "int"),
    "vol_n": (10, 60, "int"),
    "d_in": (0.5, 3.0, "float"),
    "d_out": (0.1, 1.0, "float"),
    "hold_max": (3, 48, "int"),
}


def _standardized_return(df, look_n, vol_n):
    log_close = np.log(df["close"])
    ret1 = log_close.diff()
    cum_ret = log_close.diff(look_n)
    vol = ret1.rolling(vol_n, min_periods=vol_n).std()
    standardized = cum_ret / (vol * math.sqrt(look_n))
    return standardized


def indicators(df_a, df_b, look_n, vol_n, d_in, d_out, hold_max):
    # df_a = xauusd, df_b = xagusd
    r_a = _standardized_return(df_a, look_n, vol_n)
    r_b = _standardized_return(df_b, look_n, vol_n)

    d = r_b - r_a

    session_start = 7
    session_end = 16
    hours = pd.Series(df_a.index.hour, index=df_a.index)
    in_window = (hours >= session_start) & (hours <= session_end)

    out = pd.DataFrame(index=df_a.index)
    out["r_a_std"] = r_a
    out["r_b_std"] = r_b
    out["d"] = d
    out["in_window"] = in_window
    out["d_in_thresh"] = d_in
    out["d_out_thresh"] = d_out
    return out


def generate_signals(df_a, df_b, look_n, vol_n, d_in, d_out, hold_max):
    ind = indicators(df_a, df_b, look_n, vol_n, d_in, d_out, hold_max)
    d = ind["d"]
    in_window = ind["in_window"]

    valid = d.notna()

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    d_vals = d.values
    window_vals = in_window.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        di = d_vals[i]
        win = window_vals[i]

        if position == 0:
            if win:
                if di < -d_in:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif di > d_in:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(di) < d_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(di) < d_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short