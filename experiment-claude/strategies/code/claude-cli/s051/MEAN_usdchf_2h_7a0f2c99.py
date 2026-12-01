import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_window": (250, 600, "int"),
    "k_entry": (1.5, 4.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, n_window, k_entry, z_exit, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    mean = close.rolling(n_window, min_periods=n_window).mean()
    std = close.rolling(n_window, min_periods=n_window).std()
    z = (close - mean) / std.replace(0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    z_prev = z.shift(1)

    out = pd.DataFrame(
        {
            "mean": mean,
            "std": std,
            "z": z,
            "z_prev": z_prev,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_window, k_entry, z_exit, hold_max, stop_atr):
    close = df["close"]
    ind = indicators(df, n_window, k_entry, z_exit, hold_max, stop_atr)
    z = ind["z"]
    z_prev = ind["z_prev"]
    atr = ind["atr"]

    valid = z.notna() & z_prev.notna() & atr.notna()

    entry_condition = valid & (z < -k_entry) & (z_prev < z)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    close_vals = close.values
    atr_vals = atr.values
    z_vals = z.values
    entry_cond_vals = entry_condition.values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
                entries_arr[i] = True
        else:
            bars_in_trade += 1
            stop_price = entry_price - stop_atr * atr_vals[i]
            hit_stop = (not math.isnan(stop_price)) and (close_vals[i] < stop_price)
            hit_mean = (not math.isnan(z_vals[i])) and (z_vals[i] >= -z_exit)
            hit_time = bars_in_trade >= hold_max

            if hit_stop or hit_mean or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits