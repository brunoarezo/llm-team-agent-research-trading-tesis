import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 100, "int"),
    "z_in": (1.5, 3.0, "float"),
    "z_out": (0.0, 0.5, "float"),
    "min_bps": (8, 25, "float"),
    "hold_bars": (4, 14, "int"),
}


def _ratio_z(df_a, df_b, lookback):
    a = df_a["close"].astype(float)
    b = df_b["close"].astype(float)

    common_idx = a.index.intersection(b.index)
    a = a.reindex(common_idx)
    b = b.reindex(common_idx)

    a0 = a.iloc[0]
    b0 = b.iloc[0]
    a_norm = a / a0
    b_norm = b / b0

    ratio = a_norm / b_norm

    mean = ratio.rolling(window=lookback, min_periods=lookback).mean()
    std = ratio.rolling(window=lookback, min_periods=lookback).std()

    z = (ratio - mean) / std.replace(0.0, np.nan)

    dislocation_bps = (ratio - mean).abs() / mean.replace(0.0, np.nan) * 10000.0

    return ratio, mean, std, z, dislocation_bps, common_idx


def indicators(df_a, df_b, lookback, z_in, z_out, min_bps, hold_bars):
    ratio, mean, std, z, dislocation_bps, common_idx = _ratio_z(df_a, df_b, lookback)

    out = pd.DataFrame(index=common_idx)
    out["ratio"] = ratio
    out["ratio_mean"] = mean
    out["ratio_std"] = std
    out["zscore"] = z
    out["dislocation_bps"] = dislocation_bps

    return out


def generate_signals(df_a, df_b, lookback, z_in, z_out, min_bps, hold_bars):
    ratio, mean, std, z, dislocation_bps, common_idx = _ratio_z(df_a, df_b, lookback)

    n = len(common_idx)
    entries_long = pd.Series(False, index=common_idx)
    exits_long = pd.Series(False, index=common_idx)
    entries_short = pd.Series(False, index=common_idx)
    exits_short = pd.Series(False, index=common_idx)

    z_vals = z.values
    disloc_vals = dislocation_bps.values

    valid = ~np.isnan(z_vals) & ~np.isnan(disloc_vals)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        disloc_i = disloc_vals[i]

        if position == 0:
            if zi <= -z_in and disloc_i >= min_bps:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif zi >= z_in and disloc_i >= min_bps:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if abs(zi) <= z_out or bars_in_trade >= hold_bars:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if abs(zi) <= z_out or bars_in_trade >= hold_bars:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short