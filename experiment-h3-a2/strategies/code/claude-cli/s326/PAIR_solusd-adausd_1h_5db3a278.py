import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "max_hold": (10, 300, "int"),
}


def _log_ratio(df_a, df_b):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]
    log_ratio = np.log(close_a) - np.log(close_b)
    return log_ratio


def indicators(df_a, df_b, z_n, z_in, z_out, max_hold):
    log_ratio = _log_ratio(df_a, df_b)

    mean = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    std = log_ratio.rolling(window=z_n, min_periods=z_n).std()

    zscore = (log_ratio - mean) / std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame({
        "log_ratio": log_ratio,
        "mean": mean,
        "std": std,
        "zscore": zscore,
    })
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, max_hold):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, max_hold)
    zscore = ind["zscore"]

    prev_z = zscore.shift(1)

    entries_long = (zscore < -z_in) & (prev_z >= -z_in)
    entries_short = (zscore > z_in) & (prev_z <= z_in)

    entries_long = entries_long.fillna(False)
    entries_short = entries_short.fillna(False)

    n = len(zscore)
    exits_long = pd.Series(False, index=zscore.index)
    exits_short = pd.Series(False, index=zscore.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    z_values = zscore.values
    idx = zscore.index
    entries_long_arr = entries_long.values
    entries_short_arr = entries_short.values
    exits_long_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_values[i]

        if in_long:
            bars_in_pos += 1
            revert = (not np.isnan(z)) and (z >= -z_out)
            timeout = bars_in_pos >= max_hold
            if revert or timeout:
                exits_long_arr[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            revert = (not np.isnan(z)) and (z <= z_out)
            timeout = bars_in_pos >= max_hold
            if revert or timeout:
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

    exits_long = pd.Series(exits_long_arr, index=idx)
    exits_short = pd.Series(exits_short_arr, index=idx)

    entries_long = entries_long & ~entries_short
    entries_short = entries_short & ~entries_long

    return entries_long, exits_long, entries_short, exits_short