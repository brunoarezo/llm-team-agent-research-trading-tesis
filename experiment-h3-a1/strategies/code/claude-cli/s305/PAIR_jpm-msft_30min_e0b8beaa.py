import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "vol_n": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (4, 40, "int"),
}


def _zscore_ret(df, lookback, vol_n):
    log_close = np.log(df["close"])
    cum_ret = log_close - log_close.shift(lookback)
    bar_ret = log_close.diff()
    vol = bar_ret.rolling(vol_n).std()
    z = cum_ret / vol
    return z


def indicators(df_a, df_b, lookback, vol_n, z_in, z_out, hold_max):
    z_a = _zscore_ret(df_a, lookback, vol_n)
    z_b = _zscore_ret(df_b, lookback, vol_n)
    d = z_a - z_b

    out = pd.DataFrame(index=df_a.index)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["d"] = d
    out["abs_d"] = d.abs()
    return out


def generate_signals(df_a, df_b, lookback, vol_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, lookback, vol_n, z_in, z_out, hold_max)
    d = ind["d"]

    n = len(d)
    idx = d.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    d_vals = d.values

    for i in range(n):
        dv = d_vals[i]

        if np.isnan(dv):
            continue

        if position == 0:
            if dv <= -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif dv >= z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = (abs(dv) <= z_out) or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short