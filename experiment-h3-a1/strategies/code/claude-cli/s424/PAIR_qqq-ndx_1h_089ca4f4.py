import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (15, 100, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 0.75, "float"),
    "max_hold": (5, 35, "int"),
}


def _zscore(df_a, df_b, lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    common_idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_idx]
    close_b = close_b.loc[common_idx]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std()

    z = (spread - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, mean, std, z, common_idx


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    spread, mean, std, z, common_idx = _zscore(df_a, df_b, lookback)

    out = pd.DataFrame(index=common_idx)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    spread, mean, std, z, common_idx = _zscore(df_a, df_b, lookback)

    n = len(common_idx)
    entries_long = pd.Series(False, index=common_idx)
    exits_long = pd.Series(False, index=common_idx)
    entries_short = pd.Series(False, index=common_idx)
    exits_short = pd.Series(False, index=common_idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zt = z_vals[i]

        if np.isnan(zt):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zt < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zt > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zt) < z_exit or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zt) < z_exit or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short