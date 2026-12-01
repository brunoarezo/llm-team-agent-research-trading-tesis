import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_min": (0.5, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_core(df_a, df_b, lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - mean) / std

    vol_median = std.rolling(window=500, min_periods=lookback).median()

    return spread, mean, std, z, vol_median


def indicators(df_a, df_b, lookback, z_entry, z_exit, vol_min, hold_max):
    spread, mean, std, z, vol_median = _compute_core(df_a, df_b, lookback)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["vol_median_500"] = vol_median
    out["vol_ratio"] = std / vol_median

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, vol_min, hold_max):
    spread, mean, std, z, vol_median = _compute_core(df_a, df_b, lookback)

    n = len(df_a)
    idx = df_a.index

    vol_ok = (std > vol_min * vol_median).fillna(False)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()
    valid = ~np.isnan(z_vals)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if vol_ok_vals[i] and zi < -z_entry:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok_vals[i] and zi > z_entry:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short