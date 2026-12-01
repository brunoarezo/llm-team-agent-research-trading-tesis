import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "pct_vol": (0.2, 0.8, "float"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, pct_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    vol_threshold = spread_std.rolling(500, min_periods=lookback).quantile(pct_vol)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = z
    out["vol_threshold"] = vol_threshold
    out["vol_ok"] = spread_std >= vol_threshold
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, pct_vol):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, pct_vol)
    z = ind["zscore"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = z.notna()

    raw_long_entry = (z < -z_entry) & vol_ok & valid
    raw_short_entry = (z > z_entry) & vol_ok & valid
    exit_zone = (z.abs() < z_exit) & valid

    n = len(df_a)
    long_entries = pd.Series(False, index=df_a.index)
    short_entries = pd.Series(False, index=df_a.index)
    long_exits = pd.Series(False, index=df_a.index)
    short_exits = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_zone.to_numpy()
    valid_arr = valid.to_numpy()

    long_entries_arr = np.zeros(n, dtype=bool)
    short_entries_arr = np.zeros(n, dtype=bool)
    long_exits_arr = np.zeros(n, dtype=bool)
    short_exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if raw_long_arr[i]:
                position = 1
                bars_in_pos = 0
                long_entries_arr[i] = True
            elif raw_short_arr[i]:
                position = -1
                bars_in_pos = 0
                short_entries_arr[i] = True
        else:
            bars_in_pos += 1
            should_exit = exit_arr[i] or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    long_exits_arr[i] = True
                else:
                    short_exits_arr[i] = True
                position = 0
                bars_in_pos = 0

    long_entries = pd.Series(long_entries_arr, index=df_a.index)
    short_entries = pd.Series(short_entries_arr, index=df_a.index)
    long_exits = pd.Series(long_exits_arr, index=df_a.index)
    short_exits = pd.Series(short_exits_arr, index=df_a.index)

    return long_entries, long_exits, short_entries, short_exits