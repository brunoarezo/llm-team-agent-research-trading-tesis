import pandas as pd
import numpy as np

PARAM_SPACE = {
    "min_weekday": (0, 2, "int"),
    "max_weekday": (2, 4, "int"),
    "max_hold_bars": (4, 20, "int"),
    "session_close_hour": (14, 21, "int"),
    "session_open_hour": (0, 8, "int"),
}


def indicators(df, min_weekday, max_weekday, max_hold_bars, session_close_hour, session_open_hour):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    weekday = pd.Series(idx.dayofweek, index=idx)

    is_close_bar = (hour == session_close_hour).astype(int)
    is_open_bar = (hour == session_open_hour).astype(int)

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday
    out["hour"] = hour
    out["is_close_bar"] = is_close_bar
    out["is_open_bar"] = is_open_bar
    out["in_window"] = ((weekday >= min_weekday) & (weekday <= max_weekday)).astype(int)
    return out


def generate_signals(df, min_weekday, max_weekday, max_hold_bars, session_close_hour, session_open_hour):
    idx = df.index
    n = len(df)
    hour = idx.hour
    weekday = idx.dayofweek

    is_close_bar = (hour == session_close_hour)
    is_open_bar = (hour == session_open_hour)
    lo = min(min_weekday, max_weekday)
    hi = max(min_weekday, max_weekday)
    in_window = (weekday >= lo) & (weekday <= hi)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries[:] = is_close_bar & in_window

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if is_open_bar[i] or bars_held >= max_hold_bars:
                exits[i] = True
                in_position = False
                bars_held = 0
                # No permitir reentrada en la misma barra de salida.
                if entries[i]:
                    entries[i] = False
                continue

        if entries[i]:
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits