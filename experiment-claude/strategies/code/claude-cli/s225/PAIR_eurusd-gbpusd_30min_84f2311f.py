import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "range_mult": (0.8, 1.5, "float"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, range_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - mean) / std.replace(0, np.nan)

    range_a = (df_a["high"] - df_a["low"])
    range_b = (df_b["high"] - df_b["low"])
    avg_range = (range_a + range_b) / 2.0

    half_lb = max(int(lookback / 2), 1)
    long_lb = max(int(lookback * 4), half_lb + 1)

    recent_avg_range = avg_range.rolling(half_lb, min_periods=half_lb).mean()
    hist_median_range = avg_range.rolling(long_lb, min_periods=long_lb).median()

    vol_filter = recent_avg_range > (hist_median_range * range_mult)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["recent_avg_range"] = recent_avg_range
    out["hist_median_range"] = hist_median_range
    out["vol_filter"] = vol_filter

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, range_mult):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, range_mult)
    z = ind["z"]
    vol_filter = ind["vol_filter"].fillna(False)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    vf_vals = vol_filter.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        vfi = vf_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if vfi and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vfi and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short