import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sigma_n": (10, 60, "int"),
    "min_n": (5, 40, "int"),
    "k_sigma": (1.2, 3.5, "float"),
    "hold_bars": (3, 30, "int"),
    "stop_sigma": (1.5, 5.0, "float"),
}


def indicators(df, sigma_n, min_n, k_sigma, hold_bars, stop_sigma):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    roll_std = log_ret.rolling(window=sigma_n, min_periods=sigma_n).std()

    rolling_min_prev = close.shift(1).rolling(window=min_n, min_periods=min_n).min()

    z_score = log_ret / roll_std

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["roll_std"] = roll_std
    out["z_score"] = z_score
    out["rolling_min_prev"] = rolling_min_prev
    out["below_range_low"] = (close < rolling_min_prev).astype(float)

    return out


def generate_signals(df, sigma_n, min_n, k_sigma, hold_bars, stop_sigma):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    roll_std = log_ret.rolling(window=sigma_n, min_periods=sigma_n).std()
    rolling_min_prev = close.shift(1).rolling(window=min_n, min_periods=min_n).min()

    deep_drop = log_ret < (-k_sigma * roll_std)
    below_range = close < rolling_min_prev

    raw_entry = deep_drop & below_range
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    cum_adverse_ret = 0.0

    close_vals = close.values
    log_ret_vals = log_ret.values
    roll_std_vals = roll_std.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            # accumulate adverse return since entry (from entry bar open to current close approx via log_ret)
            if not np.isnan(log_ret_vals[i]):
                cum_adverse_ret += log_ret_vals[i]

            current_std = roll_std_vals[entry_idx] if not np.isnan(roll_std_vals[entry_idx]) else roll_std_vals[i]
            stop_triggered = False
            if not np.isnan(current_std) and current_std > 0:
                if cum_adverse_ret < (-stop_sigma * current_std):
                    stop_triggered = True

            time_exit = bars_held >= hold_bars

            if stop_triggered or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                cum_adverse_ret = 0.0
        else:
            if i > 0 and raw_entry_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                cum_adverse_ret = 0.0

    return entries, exits