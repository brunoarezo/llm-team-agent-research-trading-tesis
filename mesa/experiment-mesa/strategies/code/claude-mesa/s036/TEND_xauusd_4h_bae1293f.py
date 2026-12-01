import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_win": (10, 20, "int"),
    "thr_t": (0.8, 1.6, "float"),
    "exit_t": (0.0, 0.3, "float"),
    "hold_max": (6, 12, "int"),
}


def indicators(df, n_win, thr_t, exit_t, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    mean_ret = log_ret.rolling(window=n_win).mean()
    std_ret = log_ret.rolling(window=n_win).std(ddof=1)

    t_stat = (mean_ret / std_ret) * math.sqrt(n_win)
    t_stat = t_stat.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["mean_ret"] = mean_ret
    out["std_ret"] = std_ret
    out["t_stat"] = t_stat
    return out


def generate_signals(df, n_win, thr_t, exit_t, hold_max):
    ind = indicators(df, n_win, thr_t, exit_t, hold_max)
    t_stat = ind["t_stat"]

    hour = df.index.hour
    is_hour_00 = pd.Series(hour == 0, index=df.index)
    tradable = ~is_hour_00

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    t_vals = t_stat.to_numpy()
    tradable_arr = tradable.to_numpy()

    in_position = False
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        if pending_exit:
            exits[i] = True
            in_position = False
            pending_exit = False
            entry_idx = -1

        if in_position:
            bars_held = i - entry_idx
            t_now = t_vals[i]
            t_signal_exit = (not np.isnan(t_now)) and (t_now < exit_t)
            time_exit = bars_held >= hold_max

            if t_signal_exit or time_exit:
                if tradable_arr[i]:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                else:
                    pending_exit = True
            continue

        if not in_position and not pending_exit:
            t_val = t_vals[i]
            if (not np.isnan(t_val)) and (t_val >= thr_t) and tradable_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s