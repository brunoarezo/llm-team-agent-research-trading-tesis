import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (5, 30, "int"),
    "k": (1.0, 4.0, "float"),
    "exit_ma": (5, 30, "int"),
    "hold_max": (3, 40, "int"),
    "stop_k": (0.5, 4.0, "float"),
}


def indicators(df, vol_lookback, k, exit_ma, hold_max, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    r = np.log(close / close.shift(1))
    sigma = r.rolling(vol_lookback).std()

    rng = (high - low)
    close_pos = (close - low) / rng.replace(0, np.nan)

    threshold = -k * sigma
    ma_exit = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["log_return"] = r
    out["sigma"] = sigma
    out["threshold"] = threshold
    out["close_pos_in_range"] = close_pos
    out["exit_ma"] = ma_exit
    out["stop_level_ref"] = low - stop_k * sigma
    return out


def generate_signals(df, vol_lookback, k, exit_ma, hold_max, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, vol_lookback, k, exit_ma, hold_max, stop_k)
    r = ind["log_return"]
    sigma = ind["sigma"]
    close_pos = ind["close_pos_in_range"]
    ma_exit = ind["exit_ma"]

    extreme_down = r < (-k * sigma)
    lower_third = close_pos < 0.33

    valid = sigma.notna() & r.notna() & close_pos.notna()

    entries = extreme_down & lower_third & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_sigma = np.nan
    stop_level = np.nan

    entries_arr = entries.values
    close_arr = close.values
    low_arr = low.values
    ma_exit_arr = ma_exit.values
    sigma_arr = sigma.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_signal = False

            if not np.isnan(ma_exit_arr[i]) and close_arr[i] > ma_exit_arr[i]:
                exit_signal = True

            if bars_held >= hold_max:
                exit_signal = True

            if not np.isnan(stop_level) and close_arr[i] < stop_level:
                exit_signal = True

            if exit_signal:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_sigma = np.nan
                stop_level = np.nan
                # allow re-entry evaluation on this same bar is not possible
                # (entries computed from closed bar, executed next open already
                # handled by the caller); nothing else to do here.
            continue

        if entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_low = low_arr[i]
            entry_sigma = sigma_arr[i] if not np.isnan(sigma_arr[i]) else 0.0
            stop_level = entry_low - stop_k * entry_sigma

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits