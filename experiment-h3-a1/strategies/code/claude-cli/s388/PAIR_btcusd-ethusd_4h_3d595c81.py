import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 100, "int"),
    "entry_z": (1.2, 3.0, "float"),
    "exit_z": (0.2, 1.2, "float"),
    "vol_mult": (0.8, 2.0, "float"),
    "max_hold": (6, 60, "int"),
}


def _spread_stats(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = (log_a - log_b).copy()
    m = s.rolling(window=lookback, min_periods=lookback).mean().shift(1)
    d = s.rolling(window=lookback, min_periods=lookback).std().shift(1)
    s_shifted = s.shift(1)
    z = (s_shifted - m) / d
    vol_ref = d.rolling(window=300, min_periods=30).median()
    return s, m, d, z, vol_ref


def indicators(df_a, df_b, lookback, entry_z, exit_z, vol_mult, max_hold):
    s, m, d, z, vol_ref = _spread_stats(df_a, df_b, lookback)

    out = pd.DataFrame(index=df_a.index.copy())
    out["spread"] = s
    out["spread_mean"] = m
    out["spread_std"] = d
    out["zscore"] = z
    out["vol_ref"] = vol_ref
    out["high_vol_regime"] = (d > (vol_mult * vol_ref)).astype(float)
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, vol_mult, max_hold):
    s, m, d, z, vol_ref = _spread_stats(df_a, df_b, lookback)

    high_vol = d > (vol_mult * vol_ref)

    valid = z.notna() & vol_ref.notna() & high_vol

    long_entry_raw = valid & (z <= -entry_z)
    short_entry_raw = valid & (z >= entry_z)

    z_abs = z.abs()
    exit_cond_raw = z_abs.notna() & (z_abs <= exit_z)

    n = len(df_a.index)
    long_entries = pd.Series(False, index=df_a.index)
    short_entries = pd.Series(False, index=df_a.index)
    long_exits = pd.Series(False, index=df_a.index)
    short_exits = pd.Series(False, index=df_a.index)

    long_entry_vals = long_entry_raw.to_numpy()
    short_entry_vals = short_entry_raw.to_numpy()
    exit_vals = exit_cond_raw.to_numpy()

    long_entries_arr = np.zeros(n, dtype=bool)
    short_entries_arr = np.zeros(n, dtype=bool)
    long_exits_arr = np.zeros(n, dtype=bool)
    short_exits_arr = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            can_long = bool(long_entry_vals[i])
            can_short = bool(short_entry_vals[i])
            if can_long and not can_short:
                long_entries_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif can_short and not can_long:
                short_entries_arr[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if bool(exit_vals[i]) or bars_in_pos >= max_hold:
                long_exits_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if bool(exit_vals[i]) or bars_in_pos >= max_hold:
                short_exits_arr[i] = True
                position = 0
                bars_in_pos = 0

    long_entries = pd.Series(long_entries_arr, index=df_a.index)
    short_entries = pd.Series(short_entries_arr, index=df_a.index)
    long_exits = pd.Series(long_exits_arr, index=df_a.index)
    short_exits = pd.Series(short_exits_arr, index=df_a.index)

    return long_entries, long_exits, short_entries, short_exits