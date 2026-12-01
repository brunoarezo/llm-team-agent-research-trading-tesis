import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.2, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(1.0 / close_b)

    mean_a = log_a.rolling(lookback).mean()
    std_a = log_a.rolling(lookback).std()
    mean_b = log_b.rolling(lookback).mean()
    std_b = log_b.rolling(lookback).std()

    r1 = (log_a - mean_a) / std_a.replace(0.0, np.nan)
    r2 = (log_b - mean_b) / std_b.replace(0.0, np.nan)

    spread = r1 - r2
    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    vol_median = spread_std.rolling(4 * lookback).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["r1"] = r1
    out["r2"] = r2
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["vol_median"] = vol_median
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)
    spread_std = ind["spread_std"]
    vol_median = ind["vol_median"]

    vol_ok = spread_std > vol_median

    cross_down = (z < -entry_z) & (z_prev >= -entry_z)
    cross_up = (z > entry_z) & (z_prev <= entry_z)

    entries_long = (cross_down & vol_ok).fillna(False)
    entries_short = (cross_up & vol_ok).fillna(False)

    # Exclusividad: si por algún borde numérico coincidieran, prioriza ninguna.
    both = entries_long & entries_short
    entries_long = entries_long & ~both
    entries_short = entries_short & ~both

    exits_by_z = (z.abs() < exit_z).fillna(False)

    n = len(z)
    exits_long = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    entries_long_arr = entries_long.to_numpy()
    entries_short_arr = entries_short.to_numpy()
    exits_by_z_arr = exits_by_z.to_numpy()
    exits_long_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_long:
            bars_in_pos += 1
            if exits_by_z_arr[i] or bars_in_pos >= hold_max:
                exits_long_arr[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if exits_by_z_arr[i] or bars_in_pos >= hold_max:
                exits_short_arr[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if entries_long_arr[i]:
                in_long = True
                bars_in_pos = 0
            elif entries_short_arr[i]:
                in_short = True
                bars_in_pos = 0

    exits_long = pd.Series(exits_long_arr, index=z.index)
    exits_short = pd.Series(exits_short_arr, index=z.index)

    return entries_long, exits_long, entries_short, exits_short