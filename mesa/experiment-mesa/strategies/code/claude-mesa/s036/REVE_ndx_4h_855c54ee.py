import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_win": (3, 10, "int"),
    "thr_z": (0.3, 1.2, "float"),
    "exit_z": (-0.6, 0.3, "float"),
    "hold_max": (6, 20, "int"),
}


def indicators(df, n_win, thr_z, exit_z, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # Rolling mean of the n_win closes strictly prior to the decision bar
    mean_c_prev = close.rolling(window=n_win, min_periods=n_win).mean().shift(1)

    # Rolling sample std of log returns over the n_win bars strictly prior
    s_ret_prev = log_ret.rolling(window=n_win, min_periods=n_win).std(ddof=1).shift(1)

    denom = s_ret_prev * math.sqrt(n_win)

    z = pd.Series(np.nan, index=df.index)
    valid = (denom.notna()) & (denom != 0) & (mean_c_prev.notna()) & (close > 0) & (mean_c_prev > 0)
    z.loc[valid] = np.log(close.loc[valid] / mean_c_prev.loc[valid]) / denom.loc[valid]

    out = pd.DataFrame(index=df.index)
    out["z"] = z
    out["mean_c_prev"] = mean_c_prev
    out["s_ret_prev"] = s_ret_prev
    return out


def generate_signals(df, n_win, thr_z, exit_z, hold_max):
    ind = indicators(df, n_win, thr_z, exit_z, hold_max)
    z = ind["z"]

    hour = df.index.hour
    block_hour = pd.Series((hour == 4) | (hour == 8), index=df.index)
    forbidden_hour = pd.Series(hour == 0, index=df.index)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    z_arr = z.to_numpy()
    block_arr = block_hour.to_numpy()
    forbidden_arr = forbidden_hour.to_numpy()

    position_open = False
    entry_idx = -1
    pending_exit = False  # exit condition triggered but deferred due to hour==0

    for i in range(n):
        if not position_open:
            if (not pending_exit) and block_arr[i] and (not np.isnan(z_arr[i])) and z_arr[i] <= -thr_z:
                entries[i] = True
                position_open = True
                entry_idx = i
                pending_exit = False
        else:
            bars_held = i - entry_idx
            trigger = pending_exit
            if not trigger:
                z_ok = (not np.isnan(z_arr[i])) and z_arr[i] >= exit_z
                hold_ok = bars_held >= hold_max
                trigger = z_ok or hold_ok

            if trigger:
                if forbidden_arr[i]:
                    # defer exit to next operable bar (closing hour != 0)
                    pending_exit = True
                else:
                    exits[i] = True
                    position_open = False
                    entry_idx = -1
                    pending_exit = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits