import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_med": (16, 120, "int"),
    "k_in": (1.0, 3.2, "float"),
    "max_hold": (48, 60, "int"),
}


def indicators(df, w_med, k_in, max_hold):
    close = df["close"]

    m = close.rolling(window=w_med, min_periods=w_med).median()
    d = (close - m) / m
    s = d.rolling(window=w_med, min_periods=w_med).std()
    z = d / s

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["d"] = d
    out["s"] = s
    out["z"] = z
    return out


def generate_signals(df, w_med, k_in, max_hold):
    close = df["close"]
    n = len(df)

    ind = indicators(df, w_med, k_in, max_hold)
    z = ind["z"]
    s = ind["s"]

    is_midnight = pd.Series(df.index).dt.hour.eq(0).values if hasattr(df.index, "hour") else np.zeros(n, dtype=bool)
    try:
        hours = df.index.hour
        is_midnight = (hours == 0)
    except Exception:
        is_midnight = np.zeros(n, dtype=bool)

    z_vals = z.values
    s_vals = s.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for t in range(n):
        if not np.isfinite(z_vals[t]) or not np.isfinite(s_vals[t]) or s_vals[t] <= 0:
            if in_position:
                hold = t - entry_idx
                if hold >= max_hold and not is_midnight[t]:
                    exits[t] = True
                    in_position = False
            continue

        if in_position:
            hold = t - entry_idx
            z_cross_up = z_vals[t] >= 0
            cycle_cap = hold >= max_hold

            if (z_cross_up or cycle_cap) and not is_midnight[t]:
                exits[t] = True
                in_position = False
        else:
            prev_z = z_vals[t - 1] if t - 1 >= 0 else np.nan
            if (
                np.isfinite(prev_z)
                and z_vals[t] <= -k_in
                and prev_z > -k_in
                and not is_midnight[t]
            ):
                entries[t] = True
                in_position = True
                entry_idx = t

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits