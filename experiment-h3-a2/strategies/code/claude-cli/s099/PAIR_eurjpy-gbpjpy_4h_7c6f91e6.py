import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std(ddof=0)

    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean": mean,
            "std": std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, max_hold):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, max_hold)
    z = ind["zscore"]
    n = len(z)

    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_entry:
                position = 1
                bars_in_pos = 0
                entries_long_arr[i] = True
            elif zi >= z_entry:
                position = -1
                bars_in_pos = 0
                entries_short_arr[i] = True
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) <= z_exit or bars_in_pos >= max_hold:
                    exits_long_arr[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) <= z_exit or bars_in_pos >= max_hold:
                    exits_short_arr[i] = True
                    position = 0
                    bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=df_a.index)
    exits_long = pd.Series(exits_long_arr, index=df_a.index)
    entries_short = pd.Series(entries_short_arr, index=df_a.index)
    exits_short = pd.Series(exits_short_arr, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short