import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (5, 18, "int"),
    "marg": (0.003, 0.024, "float"),
    "hold_max": (15, 56, "int"),
    "w_stop": (4, 16, "int"),
}


def indicators(df, k, marg, hold_max, w_stop):
    low = df["low"]

    l1 = low.rolling(k).min()
    l2 = l1.shift(k)
    l3 = l1.shift(2 * k)

    cond = (l1 >= l2 * (1.0 + marg)) & (l2 >= l3 * (1.0 + marg))
    cond = cond.fillna(False)

    stop_level = low.shift(1).rolling(w_stop).min()

    out = pd.DataFrame(index=df.index)
    out["l1"] = l1
    out["l2"] = l2
    out["l3"] = l3
    out["cond"] = cond.astype(float)
    out["stop_level"] = stop_level
    return out


def generate_signals(df, k, marg, hold_max, w_stop):
    close = df["close"]
    low = df["low"]
    idx = df.index

    ind = indicators(df, k, marg, hold_max, w_stop)
    cond = ind["cond"].astype(bool)
    stop_level = ind["stop_level"]

    cond_prev = cond.shift(1).fillna(False)
    ladder_complete = cond & (~cond_prev)

    is_midnight = pd.Series(idx.hour == 0, index=idx)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    stop_vals = stop_level.to_numpy()
    ladder_vals = ladder_complete.to_numpy()
    midnight_vals = is_midnight.to_numpy()

    in_position = False
    entry_idx = -1
    pending_exit = False

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            if bars_held > 0:
                exit_due = False

                if pending_exit:
                    exit_due = True
                else:
                    stop_lvl = stop_vals[t]
                    cond_a = (not np.isnan(stop_lvl)) and (close_vals[t] < stop_lvl)
                    cond_b = bars_held >= hold_max
                    if cond_a or cond_b:
                        exit_due = True

                if exit_due:
                    if midnight_vals[t]:
                        pending_exit = True
                    else:
                        exits[t] = True
                        in_position = False
                        entry_idx = -1
                        pending_exit = False
            continue

        if (not in_position) and ladder_vals[t] and (not midnight_vals[t]):
            entries[t] = True
            in_position = True
            entry_idx = t
            pending_exit = False

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits