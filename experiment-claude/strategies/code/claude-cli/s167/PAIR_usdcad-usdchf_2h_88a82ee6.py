import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_n": (15, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    cum_ret_a = log_ret_a.rolling(lookback).sum()
    cum_ret_b = log_ret_b.rolling(lookback).sum()

    std_ret_a = log_ret_a.rolling(lookback).std()
    std_ret_b = log_ret_b.rolling(lookback).std()

    norm_a = cum_ret_a / std_ret_a
    norm_b = cum_ret_b / std_ret_b

    spread = norm_a - norm_b

    spread_mean = spread.rolling(z_n).mean()
    spread_std = spread.rolling(z_n).std()

    z = (spread - spread_mean) / spread_std

    disp_window = 4 * z_n
    disp_median = spread_std.rolling(disp_window).median()
    disp_filter = spread_std > disp_median

    out = pd.DataFrame(
        {
            "log_ret_a": log_ret_a,
            "log_ret_b": log_ret_b,
            "cum_ret_a": cum_ret_a,
            "cum_ret_b": cum_ret_b,
            "std_ret_a": std_ret_a,
            "std_ret_b": std_ret_b,
            "norm_a": norm_a,
            "norm_b": norm_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "disp_median": disp_median,
            "disp_filter": disp_filter,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max)

    z_vals = ind["z"].to_numpy()
    disp_vals = ind["disp_filter"].to_numpy()

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if not np.isfinite(zi):
            continue

        if position == 0:
            if di and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif di and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0

        elif position == 1:
            bars_in_position += 1
            if abs(zi) < z_exit or bars_in_position >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_position = 0

        elif position == -1:
            bars_in_position += 1
            if abs(zi) < z_exit or bars_in_position >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short