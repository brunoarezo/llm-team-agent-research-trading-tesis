import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "hold_bars": (6, 14, "int"),
}


def indicators(df, hora_entrada, hold_bars):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx).astype(float)
    dayofweek = pd.Series(idx.dayofweek, index=idx).astype(float)
    is_entry_hour = (hour == float(hora_entrada)).astype(float)
    is_weekday = (dayofweek <= 4).astype(float)

    out = pd.DataFrame(
        {
            "hour": hour,
            "dayofweek": dayofweek,
            "is_entry_hour": is_entry_hour,
            "is_weekday": is_weekday,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, hold_bars):
    ind = indicators(df, hora_entrada, hold_bars)
    n = len(df)

    entries = (ind["is_entry_hour"] > 0.5) & (ind["is_weekday"] > 0.5)
    entries = entries.fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + int(hold_bars)
    exit_positions = exit_positions[exit_positions < n]

    exits_arr = np.zeros(n, dtype=bool)
    exits_arr[exit_positions] = True
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits