import numpy as np
import pandas as pd

PARAM_SPACE = {
    "close_frac": (0.10, 0.40, "float"),
    "z_ret": (1.0, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "tic_mult": (1.2, 3.0, "float"),
    "exit_frac": (0.3, 1.0, "float"),
}

HOLD_MAX = 12


def indicators(df, close_frac, z_ret, vol_n, tic_mult, exit_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    ret = close.pct_change()
    ret_std = ret.rolling(vol_n, min_periods=vol_n).std()
    ret_z = ret / ret_std.replace(0.0, np.nan)

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()
    vol_ratio = volume / vol_median.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["close_pos"] = close_pos
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["ret_z"] = ret_z
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, close_frac, z_ret, vol_n, tic_mult, exit_frac):
    ind = indicators(df, close_frac, z_ret, vol_n, tic_mult, exit_frac)

    close_pos = ind["close_pos"]
    ret_z = ind["ret_z"]
    vol_ratio = ind["vol_ratio"]
    bar_range = ind["bar_range"]

    extreme_close = close_pos < close_frac
    weak_return = ret_z < -z_ret
    tic_expansion = vol_ratio > tic_mult

    setup = (extreme_close & weak_return & tic_expansion).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = df["close"].to_numpy()
    range_vals = bar_range.to_numpy()
    setup_vals = setup.to_numpy()

    in_position = False
    entry_bar_idx = -1
    entry_range = np.nan
    entry_close = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar_idx
            target = entry_close + exit_frac * entry_range
            recovered = (not np.isnan(target)) and (close_vals[i] >= target)
            timed_out = bars_held >= HOLD_MAX
            if recovered or timed_out:
                exits[i] = True
                in_position = False

        if (not in_position) and i > 0 and setup_vals[i - 1]:
            r = range_vals[i - 1]
            c = close_vals[i - 1]
            if not np.isnan(r) and r > 0:
                entries[i] = True
                in_position = True
                entry_bar_idx = i
                entry_range = r
                entry_close = c

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)
    return entries, exits