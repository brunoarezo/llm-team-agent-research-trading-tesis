import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "acc_n": (10, 80, "int"),
    "entry": (1.0, 6.0, "float"),
    "exit_buffer": (0.0, 1.5, "float"),
    "hold_max": (20, 200, "int"),
}


def _norm_returns(df, vol_n):
    log_ret = np.log(df["close"]).diff()
    vol = log_ret.rolling(vol_n, min_periods=vol_n).std()
    vol_safe = vol.replace(0.0, np.nan)
    return log_ret / vol_safe


def indicators(df_a, df_b, vol_n, acc_n, entry, exit_buffer, hold_max):
    ret_norm_a = _norm_returns(df_a, vol_n)
    ret_norm_b = _norm_returns(df_b, vol_n)

    diff = ret_norm_a - ret_norm_b
    d = diff.rolling(acc_n, min_periods=acc_n).sum()

    out = pd.DataFrame(index=df_a.index)
    out["ret_norm_a"] = ret_norm_a
    out["ret_norm_b"] = ret_norm_b
    out["d"] = d
    out["entry_upper"] = float(entry)
    out["entry_lower"] = -float(entry)
    out["exit_level"] = float(exit_buffer)
    return out


def generate_signals(df_a, df_b, vol_n, acc_n, entry, exit_buffer, hold_max):
    ind = indicators(df_a, df_b, vol_n, acc_n, entry, exit_buffer, hold_max)
    d = ind["d"]
    n = len(d)

    entries_long = pd.Series(False, index=d.index)
    exits_long = pd.Series(False, index=d.index)
    entries_short = pd.Series(False, index=d.index)
    exits_short = pd.Series(False, index=d.index)

    d_vals = d.values
    valid = ~np.isnan(d_vals)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        di = d_vals[i]

        if position == 0:
            if di <= -entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif di >= entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if di >= exit_buffer or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if di <= -exit_buffer or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short