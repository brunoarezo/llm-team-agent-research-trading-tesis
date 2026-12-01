import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_floor": (0.3, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, vol_floor, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_spread = np.log(close_a) - np.log(close_b)

    mean = log_spread.rolling(z_win, min_periods=z_win).mean()
    std = log_spread.rolling(z_win, min_periods=z_win).std()

    mean_shift = mean.shift(1)
    std_shift = std.shift(1)

    z = (log_spread - mean_shift) / std_shift.replace(0, np.nan)

    long_win = int(z_win * 3)
    std_median_long = std.rolling(long_win, min_periods=long_win).median()
    std_median_long_shift = std_median_long.shift(1)

    vol_ok = std_shift > (vol_floor * std_median_long_shift)

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["mean"] = mean_shift
    out["std"] = std_shift
    out["z"] = z
    out["std_median_long"] = std_median_long_shift
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, vol_floor, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, vol_floor, hold_max)

    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = z.notna()

    cheap = valid & vol_ok & (z < -z_entry)
    expensive = valid & vol_ok & (z > z_entry)
    inside = valid & (z.abs() < z_exit)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0
    bars_in_pos = 0

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    inside_arr = inside.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if cheap_arr[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif expensive_arr[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if inside_arr[i] or bars_in_pos >= hold_max:
                position = 0
                bars_in_pos = 0
                xl[i] = True
        elif position == -1:
            bars_in_pos += 1
            if inside_arr[i] or bars_in_pos >= hold_max:
                position = 0
                bars_in_pos = 0
                xs[i] = True

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short