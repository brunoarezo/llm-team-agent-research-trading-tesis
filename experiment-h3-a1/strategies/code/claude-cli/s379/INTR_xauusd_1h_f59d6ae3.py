import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "hold_bars": (1, 12, "int"),
    "min_gap_bars": (1, 24, "int"),
}


def indicators(df, entry_hour, hold_bars, min_gap_bars):
    hour = df.index.hour
    bar_return = df["close"] - df["open"]

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["bar_return"] = bar_return
    out["is_entry_hour"] = (hour == entry_hour).astype(int)
    out["negative_return"] = (bar_return < 0).astype(int)
    return out


def generate_signals(df, entry_hour, hold_bars, min_gap_bars):
    hour = df.index.hour
    bar_return = df["close"] - df["open"]

    is_entry_hour = (hour == entry_hour)
    is_negative = (bar_return < 0)

    entries = is_entry_hour & is_negative
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())

    last_exit_pos = -min_gap_bars - 1
    filtered_entries = np.zeros(n, dtype=bool)

    for pos in entry_positions:
        if pos - last_exit_pos > min_gap_bars:
            filtered_entries[pos] = True
            exit_pos = pos + hold_bars
            if exit_pos < n:
                exits.iloc[exit_pos] = True
            last_exit_pos = pos + hold_bars

    entries = pd.Series(filtered_entries, index=df.index)

    return entries, exits