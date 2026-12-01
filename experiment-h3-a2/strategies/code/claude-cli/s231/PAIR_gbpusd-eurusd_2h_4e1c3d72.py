import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore(close, lookback):
    log_ret = np.log(close)
    mean = log_ret.rolling(lookback, min_periods=lookback).mean()
    std = log_ret.rolling(lookback, min_periods=lookback).std()
    z = (log_ret - mean) / std
    return log_ret, mean, std, z


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    r_a, mean_a, std_a, z_a = _zscore(df_a["close"], lookback)
    r_b, mean_b, std_b, z_b = _zscore(df_b["close"], lookback)

    spread = z_b - z_a

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["mean_a"] = mean_a
    out["mean_b"] = mean_b
    out["std_a"] = std_a
    out["std_b"] = std_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_abs"] = spread.abs()
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)
    spread = ind["spread"]

    n = len(spread)
    entries_long = pd.Series(False, index=spread.index)
    exits_long = pd.Series(False, index=spread.index)
    entries_short = pd.Series(False, index=spread.index)
    exits_short = pd.Series(False, index=spread.index)

    spread_vals = spread.to_numpy()
    valid = ~np.isnan(spread_vals)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        s = spread_vals[i]

        if position == 0:
            if s < -z_entry:
                position = 1
                bars_in_pos = 0
                entries_long_arr[i] = True
            elif s > z_entry:
                position = -1
                bars_in_pos = 0
                entries_short_arr[i] = True
        else:
            bars_in_pos += 1
            should_exit = (abs(s) < z_exit) or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    exits_long_arr[i] = True
                else:
                    exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=spread.index)
    exits_long = pd.Series(exits_long_arr, index=spread.index)
    entries_short = pd.Series(entries_short_arr, index=spread.index)
    exits_short = pd.Series(exits_short_arr, index=spread.index)

    return entries_long, exits_long, entries_short, exits_short