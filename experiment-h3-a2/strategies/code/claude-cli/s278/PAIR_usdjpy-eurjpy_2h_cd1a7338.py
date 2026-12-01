import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_pct": (50.0, 95.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, vol_pct, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ratio = (log_a - log_b).reindex(df_a.index)

    mean = ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = ratio.rolling(window=z_window, min_periods=z_window).std()

    z = (ratio - mean) / std.replace(0.0, np.nan)

    vol_threshold = std.rolling(window=250, min_periods=z_window).quantile(vol_pct / 100.0)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_threshold"] = vol_threshold
    out["low_vol_regime"] = std <= vol_threshold

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, vol_pct, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, vol_pct, hold_max)

    z_prev = ind["z"].shift(1)
    low_vol_prev = ind["low_vol_regime"].shift(1)

    valid = z_prev.notna() & low_vol_prev.notna()

    raw_long_entry = valid & low_vol_prev & (z_prev <= -z_entry)
    raw_short_entry = valid & low_vol_prev & (z_prev >= z_entry)

    exit_signal = valid & (z_prev.abs() <= z_exit)

    n = len(df_a)
    long_entries = pd.Series(False, index=df_a.index)
    short_entries = pd.Series(False, index=df_a.index)
    long_exits = pd.Series(False, index=df_a.index)
    short_exits = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_signal.to_numpy()

    long_entries_arr = np.zeros(n, dtype=bool)
    short_entries_arr = np.zeros(n, dtype=bool)
    long_exits_arr = np.zeros(n, dtype=bool)
    short_exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_long_arr[i]:
                position = 1
                bars_in_trade = 0
                long_entries_arr[i] = True
            elif raw_short_arr[i]:
                position = -1
                bars_in_trade = 0
                short_entries_arr[i] = True
        elif position == 1:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                position = 0
                bars_in_trade = 0
                long_exits_arr[i] = True
        elif position == -1:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                position = 0
                bars_in_trade = 0
                short_exits_arr[i] = True

    long_entries = pd.Series(long_entries_arr, index=df_a.index)
    short_entries = pd.Series(short_entries_arr, index=df_a.index)
    long_exits = pd.Series(long_exits_arr, index=df_a.index)
    short_exits = pd.Series(short_exits_arr, index=df_a.index)

    return long_entries, long_exits, short_entries, short_exits