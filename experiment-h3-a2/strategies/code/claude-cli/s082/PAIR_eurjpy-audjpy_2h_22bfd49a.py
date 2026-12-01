import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_z": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_n": (20, 150, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, lookback_z, entry_z, exit_z, vol_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean = spread.rolling(lookback_z).mean()
    std = spread.rolling(lookback_z).std()
    z = (spread - mean) / std

    ret_a = log_a.diff()
    vol_a = ret_a.rolling(vol_n).std()
    vol_median = vol_a.rolling(lookback_z).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_median"] = vol_median
    out["low_vol_regime"] = vol_a < vol_median

    return out


def generate_signals(df_a, df_b, lookback_z, entry_z, exit_z, vol_n, hold_max):
    ind = indicators(df_a, df_b, lookback_z, entry_z, exit_z, vol_n, hold_max)

    z = ind["z"]
    low_vol = ind["low_vol_regime"]

    valid = z.notna() & low_vol.notna()

    raw_entries_long = valid & low_vol & (z < -entry_z)
    raw_entries_short = valid & low_vol & (z > entry_z)

    raw_exit_zone = z.abs() < exit_z

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values
    raw_long_vals = raw_entries_long.values
    raw_short_vals = raw_entries_short.values
    exit_zone_vals = raw_exit_zone.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            time_stop = bars_in_pos >= hold_max
            if position == 1:
                if exit_zone_vals[i] or time_stop:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if exit_zone_vals[i] or time_stop:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short