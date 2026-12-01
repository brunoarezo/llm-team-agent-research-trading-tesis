import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "entry_hour": (0, 23, "int"),
    "exit_dow": (0, 4, "int"),
    "exit_hour": (0, 23, "int"),
    "hold_max": (24, 168, "int"),
}


def _spread(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, entry_dow, entry_hour, exit_dow, exit_hour, hold_max):
    idx = df_a.index.intersection(df_b.index)
    spread = _spread(df_a.loc[idx], df_b.loc[idx])

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_entry_bar = (dow == entry_dow) & (hour >= entry_hour)
    prev_is_entry_bar = is_entry_bar.shift(1).fillna(False).astype(bool)
    first_entry_bar = is_entry_bar & (~prev_is_entry_bar)

    is_exit_bar = (dow == exit_dow) & (hour >= exit_hour)
    prev_is_exit_bar = is_exit_bar.shift(1).fillna(False).astype(bool)
    first_exit_bar = is_exit_bar & (~prev_is_exit_bar)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["dow"] = dow
    out["hour"] = hour
    out["first_entry_bar"] = first_entry_bar
    out["first_exit_bar"] = first_exit_bar
    return out


def generate_signals(df_a, df_b, entry_dow, entry_hour, exit_dow, exit_hour, hold_max):
    ind = indicators(df_a, df_b, entry_dow, entry_hour, exit_dow, exit_hour, hold_max)
    idx = ind.index
    n = len(idx)

    first_entry_bar = ind["first_entry_bar"].to_numpy()
    first_exit_bar = ind["first_exit_bar"].to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            forced_exit = bars_since_entry >= hold_max
            scheduled_exit = first_exit_bar[i]
            if (scheduled_exit or forced_exit) and not first_entry_bar[i]:
                exits_long[i] = True
                in_position = False
                bars_since_entry = 0
                continue

        if (not in_position) and first_entry_bar[i]:
            entries_long[i] = True
            in_position = True
            bars_since_entry = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    return entries_long, exits_long, entries_short, exits_short