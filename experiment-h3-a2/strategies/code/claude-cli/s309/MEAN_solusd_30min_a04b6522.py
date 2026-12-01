import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (3, 12, "int"),
    "vol_window": (30, 200, "int"),
    "k_sigma": (1.5, 3.5, "float"),
    "ma_exit": (5, 40, "int"),
    "hold_max": (10, 96, "int"),
}


def indicators(df, n_barras, vol_window, k_sigma, ma_exit, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    ret_n = np.log(close / close.shift(n_barras))

    vol_n = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

    threshold = -k_sigma * vol_n

    low_prev_n = df["low"].shift(1).rolling(window=n_barras, min_periods=n_barras).min()

    ma_exit_line = close.rolling(window=ma_exit, min_periods=ma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol_n"] = vol_n
    out["threshold"] = threshold
    out["low_prev_n"] = low_prev_n
    out["ma_exit"] = ma_exit_line

    return out


def generate_signals(df, n_barras, vol_window, k_sigma, ma_exit, hold_max):
    ind = indicators(df, n_barras, vol_window, k_sigma, ma_exit, hold_max)
    close = df["close"]

    crash_condition = ind["ret_n"] < ind["threshold"]
    still_falling = close < ind["low_prev_n"]

    entries = (crash_condition & still_falling).fillna(False)

    above_ma = (close > ind["ma_exit"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    above_ma_arr = above_ma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if above_ma_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits