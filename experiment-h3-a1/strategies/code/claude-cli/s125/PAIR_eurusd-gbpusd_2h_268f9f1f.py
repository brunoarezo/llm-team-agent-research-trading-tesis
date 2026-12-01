import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _compute_core(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a_close = df_a.loc[idx, "close"].astype(float)
    b_close = df_b.loc[idx, "close"].astype(float)

    spread = np.log(a_close) - np.log(b_close)
    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std(ddof=0)
    std_safe = std.where(std > 0, other=np.nan)
    z = (spread - mean) / std_safe

    median_window = 4 * lookback
    sd_median = std.rolling(median_window, min_periods=median_window).median()
    sd_filter = std > sd_median

    return idx, spread, mean, std, z, sd_median, sd_filter


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    idx, spread, mean, std, z, sd_median, sd_filter = _compute_core(
        df_a, df_b, lookback, z_entry, z_exit, hold_max
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "z": z,
            "sd_median": sd_median,
            "sd_filter": sd_filter.astype(bool),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    idx, spread, mean, std, z, sd_median, sd_filter = _compute_core(
        df_a, df_b, lookback, z_entry, z_exit, hold_max
    )

    valid = z.notna() & sd_filter.astype(bool)
    raw_long_entry = (valid & (z <= -z_entry)).to_numpy()
    raw_short_entry = (valid & (z >= z_entry)).to_numpy()
    z_vals = z.to_numpy()
    n = len(z_vals)

    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_is_nan = np.isnan(zi)

        if position == 0:
            if raw_long_entry[i]:
                long_entries[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry[i]:
                short_entries[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            cross_back = (not z_is_nan) and (abs(zi) <= z_exit)
            if cross_back or bars_in_pos >= hold_max:
                long_exits[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            cross_back = (not z_is_nan) and (abs(zi) <= z_exit)
            if cross_back or bars_in_pos >= hold_max:
                short_exits[i] = True
                position = 0
                bars_in_pos = 0

    long_entries = pd.Series(long_entries, index=idx)
    long_exits = pd.Series(long_exits, index=idx)
    short_entries = pd.Series(short_entries, index=idx)
    short_exits = pd.Series(short_exits, index=idx)

    return long_entries, long_exits, short_entries, short_exits