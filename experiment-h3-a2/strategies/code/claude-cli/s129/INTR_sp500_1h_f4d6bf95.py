import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 22, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_entrada, hold_bars):
    hour_of_day = pd.Series(df.index.hour, index=df.index, dtype=float)
    is_target_hour = (hour_of_day == float(hora_entrada)).astype(float)

    day = pd.Series(df.index.normalize(), index=df.index)
    prev_day = day.shift(1)
    new_day = (day != prev_day).astype(float)
    if len(new_day) > 0:
        new_day.iloc[0] = 1.0

    out = pd.DataFrame(
        {
            "hour_of_day": hour_of_day,
            "is_target_hour": is_target_hour,
            "new_day": new_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hold_bars):
    ind = indicators(df, hora_entrada, hold_bars)

    hour_arr = ind["hour_of_day"].to_numpy()
    new_day_arr = ind["new_day"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            day_changed = new_day_arr[i]
            if day_changed or bars_since_entry >= hold_bars:
                exits[i] = True
                in_position = False

        if (not in_position) and (hour_arr[i] == float(hora_entrada)):
            entries[i] = True
            in_position = True
            bars_since_entry = 0

    if in_position and n > 0:
        exits[-1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits