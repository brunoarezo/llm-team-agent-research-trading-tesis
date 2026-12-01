import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "hold_max": (5, 120, "int"),
}


def _build_spread(df_a, df_b, lookback):
    # r = log(audusd) - log(1/usdcad) = log(audusd) + log(usdcad)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a + log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    r = r.reindex(df_a.index)

    mean = r.rolling(window=lookback, min_periods=lookback).mean().shift(1)
    std = r.rolling(window=lookback, min_periods=lookback).std().shift(1)

    vol_median = std.rolling(window=250, min_periods=250).median().shift(1)

    upper_entry = mean + std.abs() * 0  # placeholder to keep alignment explicit
    return r, mean, std, vol_median


def indicators(df_a, df_b, lookback, z_entry, z_exit, vol_cap, hold_max):
    r, mean, std, vol_median = _build_spread(df_a, df_b, lookback)

    z = (r - mean) / std

    band_lower_entry = mean - z_entry * std
    band_upper_entry = mean + z_entry * std
    band_lower_exit = mean - z_exit * std
    band_upper_exit = mean + z_exit * std

    vol_ok = std <= (vol_cap * vol_median)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_median"] = vol_median
    out["vol_ok"] = vol_ok
    out["band_lower_entry"] = band_lower_entry
    out["band_upper_entry"] = band_upper_entry
    out["band_lower_exit"] = band_lower_exit
    out["band_upper_exit"] = band_upper_exit
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, vol_cap, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, vol_cap, hold_max)

    r = ind["r"]
    valid = r.notna() & ind["mean"].notna() & ind["std"].notna() & ind["vol_median"].notna() & (ind["std"] > 0)

    cheap_raw = valid & ind["vol_ok"] & (r < ind["band_lower_entry"])
    expensive_raw = valid & ind["vol_ok"] & (r > ind["band_upper_entry"])

    exit_long_level_raw = valid & (r > ind["band_lower_exit"])
    exit_short_level_raw = valid & (r < ind["band_upper_exit"])

    n = len(df_a.index)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    cheap_arr = cheap_raw.to_numpy()
    expensive_arr = expensive_raw.to_numpy()
    exit_long_arr = exit_long_level_raw.to_numpy()
    exit_short_arr = exit_short_level_raw.to_numpy()
    valid_arr = valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_arr[i]:
            if position != 0:
                bars_in_pos += 1
            continue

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
            if exit_long_arr[i] or bars_in_pos >= hold_max:
                position = 0
                xl[i] = True
        elif position == -1:
            bars_in_pos += 1
            if exit_short_arr[i] or bars_in_pos >= hold_max:
                position = 0
                xs[i] = True

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short