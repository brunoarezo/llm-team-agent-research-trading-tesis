import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (20, 200, "int"),
    "entry_z": (1.5, 3.5, "float"),
    "exit_z": (0.2, 1.5, "float"),
    "vol_mult": (0.8, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback_bars, entry_z, exit_z, vol_mult, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    mean = spread.rolling(lookback_bars).mean()
    std = spread.rolling(lookback_bars).std()
    z = (spread - mean) / std

    vol_a = df_a["volume"]
    vol_mean_a = vol_a.rolling(lookback_bars).mean()
    activity_ratio = vol_a / vol_mean_a
    activity_filter = activity_ratio > vol_mult

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["tick_volume_a"] = vol_a
    out["tick_volume_mean_a"] = vol_mean_a
    out["activity_ratio"] = activity_ratio
    out["activity_filter"] = activity_filter

    return out


def generate_signals(df_a, df_b, lookback_bars, entry_z, exit_z, vol_mult, hold_max):
    ind = indicators(df_a, df_b, lookback_bars, entry_z, exit_z, vol_mult, hold_max)
    z = ind["zscore"]
    activity_ok = ind["activity_filter"].fillna(False)

    valid = z.notna()

    raw_long_entry = (z < -entry_z) & activity_ok & valid
    raw_short_entry = (z > entry_z) & activity_ok & valid

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if abs(zi) < exit_z or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if abs(zi) < exit_z or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short