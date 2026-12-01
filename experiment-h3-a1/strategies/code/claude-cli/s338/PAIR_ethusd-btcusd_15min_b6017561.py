import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_len": (2, 20, "int"),
    "vol_len": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 96, "int"),
}


def indicators(df_a, df_b, ret_len, vol_len, z_in, z_out, hold_max):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(ret_len)
    r_b = log_b - log_b.shift(ret_len)

    dv = r_a - r_b
    sigma = dv.rolling(window=vol_len, min_periods=vol_len).std()

    z = dv / sigma

    out = pd.DataFrame(index=common_idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["dv"] = dv
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ret_len, vol_len, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ret_len, vol_len, z_in, z_out, hold_max)
    idx = ind.index
    z = ind["z"]

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna()

    raw_entry_long = valid & (z < -z_in)
    raw_entry_short = valid & (z > z_in)
    raw_exit_signal = valid & (z.abs() < z_out)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    n = len(idx)
    entries_long_vals = [False] * n
    exits_long_vals = [False] * n
    entries_short_vals = [False] * n
    exits_short_vals = [False] * n

    el = raw_entry_long.to_numpy()
    es = raw_entry_short.to_numpy()
    ex = raw_exit_signal.to_numpy()

    for i in range(n):
        if position == 0:
            if el[i]:
                position = 1
                bars_in_pos = 0
                entries_long_vals[i] = True
            elif es[i]:
                position = -1
                bars_in_pos = 0
                entries_short_vals[i] = True
        elif position == 1:
            bars_in_pos += 1
            if ex[i] or bars_in_pos >= hold_max:
                exits_long_vals[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if ex[i] or bars_in_pos >= hold_max:
                exits_short_vals[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_vals, index=idx)
    exits_long = pd.Series(exits_long_vals, index=idx)
    entries_short = pd.Series(entries_short_vals, index=idx)
    exits_short = pd.Series(exits_short_vals, index=idx)

    return entries_long, exits_long, entries_short, exits_short