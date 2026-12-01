import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (13, 20, "int"),
    "entry_day1": (0, 4, "int"),
    "entry_day2": (0, 4, "int"),
    "hold_bars": (2, 15, "int"),
    "crash_pct": (0.01, 0.06, "float"),
}


def _session_open(df):
    day_key = df.index.normalize()
    grp = df.groupby(day_key)["open"]
    session_open = grp.transform("first")
    return session_open


def indicators(df, entry_hour, entry_day1, entry_day2, hold_bars, crash_pct):
    hour = df.index.hour
    dow = df.index.dayofweek

    session_open = _session_open(df)
    session_return = df["close"] / session_open - 1.0

    is_entry_hour = pd.Series((hour == entry_hour).astype(float), index=df.index)
    d1 = int(entry_day1)
    d2 = int(entry_day2)
    is_entry_day = pd.Series((np.isin(dow, [d1, d2])).astype(float), index=df.index)
    not_crash = pd.Series((session_return > -crash_pct).astype(float), index=df.index)

    out = pd.DataFrame(
        {
            "session_open": session_open,
            "session_return": session_return,
            "is_entry_hour": is_entry_hour,
            "is_entry_day": is_entry_day,
            "not_crash": not_crash,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, entry_day1, entry_day2, hold_bars, crash_pct):
    ind = indicators(df, entry_hour, entry_day1, entry_day2, hold_bars, crash_pct)

    entries = (
        (ind["is_entry_hour"] > 0.5)
        & (ind["is_entry_day"] > 0.5)
        & (ind["not_crash"] > 0.5)
    )
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_arr = np.zeros(n, dtype=bool)
    exit_positions = entry_idx + int(hold_bars)
    valid = exit_positions[exit_positions < n]
    exit_arr[valid] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits