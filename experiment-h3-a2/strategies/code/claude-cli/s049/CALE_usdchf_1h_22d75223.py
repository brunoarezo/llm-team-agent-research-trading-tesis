import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 23, "int"),
    "hora_salida": (0, 8, "int"),
    "filtro_n": (24, 168, "int"),
    "hold_max": (4, 60, "int"),
}


def indicators(df, hora_entrada, hora_salida, filtro_n, hold_max):
    close = df["close"]

    ret_filtro = close.pct_change(filtro_n)
    hour_of_day = pd.Series(df.index.hour, index=df.index, dtype=float)
    day_of_week = pd.Series(df.index.dayofweek, index=df.index, dtype=float)

    out = pd.DataFrame(
        {
            "ret_filtro": ret_filtro,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, filtro_n, hold_max):
    close = df["close"]
    n = len(df)

    hour = df.index.hour.to_numpy()
    dow = df.index.dayofweek.to_numpy()  # Monday=0 ... Friday=4, Sunday=6

    ret_filtro = close.pct_change(filtro_n).to_numpy()

    is_friday_window = (dow == 4) & (hour >= hora_entrada)
    friday_filter_ok = ret_filtro < 0
    raw_entries = is_friday_window & friday_filter_ok

    is_monday_exit_time = (dow == 0) & (hour >= hora_salida)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            if raw_entries[i]:
                entries[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            cond_time = is_monday_exit_time[i]
            cond_hold = bars_held >= hold_max
            if cond_time or cond_hold:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits