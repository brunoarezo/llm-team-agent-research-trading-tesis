import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (20, 300, "int"),
    "vol_lookback": (200, 800, "int"),
}


def _compute_core(df_a, df_b, lookback, vol_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a + log_b

    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()

    zscore = (spread - mean) / std

    std_median = std.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    vol_ok = std > std_median

    return spread, mean, std, zscore, std_median, vol_ok


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_lookback):
    spread, mean, std, zscore, std_median, vol_ok = _compute_core(
        df_a, df_b, lookback, vol_lookback
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["std_median"] = std_median
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_lookback):
    spread, mean, std, zscore, std_median, vol_ok = _compute_core(
        df_a, df_b, lookback, vol_lookback
    )

    n = len(df_a)
    idx = df_a.index

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    valid = ~np.isnan(z_vals) & vol_ok_vals

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_position = 0

    long_entries_arr = np.zeros(n, dtype=bool)
    long_exits_arr = np.zeros(n, dtype=bool)
    short_entries_arr = np.zeros(n, dtype=bool)
    short_exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            if position != 0:
                bars_in_position += 1
            continue

        z = z_vals[i]

        if position == 0:
            if z < -z_entry:
                long_entries_arr[i] = True
                position = 1
                bars_in_position = 0
            elif z > z_entry:
                short_entries_arr[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if abs(z) < z_exit or bars_in_position >= hold_max:
                long_exits_arr[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(z) < z_exit or bars_in_position >= hold_max:
                short_exits_arr[i] = True
                position = 0
                bars_in_position = 0

    long_entries = pd.Series(long_entries_arr, index=idx)
    long_exits = pd.Series(long_exits_arr, index=idx)
    short_entries = pd.Series(short_entries_arr, index=idx)
    short_exits = pd.Series(short_exits_arr, index=idx)

    return long_entries, long_exits, short_entries, short_exits