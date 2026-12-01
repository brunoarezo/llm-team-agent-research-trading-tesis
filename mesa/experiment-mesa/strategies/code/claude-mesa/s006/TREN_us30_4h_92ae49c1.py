import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_base": (6, 34, "int"),
    "k_prev": (1, 4, "int"),
    "w_exit": (12, 46, "int"),
    "hold_max": (44, 165, "int"),
}


def indicators(df, w_base, k_prev, w_exit, hold_max):
    close = df["close"]
    low = df["low"]

    c_max = close.rolling(window=w_base, min_periods=w_base).max()
    l_rec = low.rolling(window=w_base, min_periods=w_base).min()

    shift_amount = k_prev * w_base
    l_ant = low.shift(shift_amount).rolling(window=w_base, min_periods=w_base).min()

    exit_min_prev = close.shift(1).rolling(window=w_exit, min_periods=w_exit).min()

    out = pd.DataFrame(index=df.index)
    out["c_max"] = c_max
    out["l_rec"] = l_rec
    out["l_ant"] = l_ant
    out["exit_min_prev"] = exit_min_prev
    return out


def generate_signals(df, w_base, k_prev, w_exit, hold_max):
    ind = indicators(df, w_base, k_prev, w_exit, hold_max)
    close = df["close"]
    index = df.index

    is_midnight = pd.Series(index.hour == 0, index=index)

    cond_close_is_max = close >= ind["c_max"]
    cond_floor_rising = ind["l_rec"] > ind["l_ant"]

    raw_entry = cond_close_is_max & cond_floor_rising
    raw_entry = raw_entry.fillna(False)

    entries = raw_entry & (~is_midnight)
    entries = entries.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    exit_min_prev_arr = ind["exit_min_prev"].to_numpy()
    midnight_arr = is_midnight.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        if pending_exit:
            if midnight_arr[i]:
                pass
            else:
                exits_arr[i] = True
                in_position = False
                pending_exit = False
                entry_idx = -1
                continue

        if in_position:
            bars_held = i - entry_idx
            trail_exit = False
            if not np.isnan(exit_min_prev_arr[i]):
                trail_exit = close_arr[i] < exit_min_prev_arr[i]
            time_exit = bars_held >= hold_max

            if trail_exit or time_exit:
                if midnight_arr[i]:
                    pending_exit = True
                else:
                    exits_arr[i] = True
                    in_position = False
                    entry_idx = -1

        if not in_position and not pending_exit:
            if entries_arr[i]:
                in_position = True
                entry_idx = i

    exits = pd.Series(exits_arr, index=index)

    return entries, exits