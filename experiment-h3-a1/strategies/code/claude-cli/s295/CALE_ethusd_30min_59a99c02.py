import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (4, 6, "int"),
    "hora_entrada": (0, 23, "int"),
    "dia_salida": (0, 2, "int"),
    "hora_salida": (0, 23, "int"),
    "hold_max": (100, 400, "int"),
}


def indicators(df, dia_entrada, hora_entrada, dia_salida, hora_salida, hold_max):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_entry_slot = ((dow == dia_entrada) & (hour == hora_entrada)).astype(int)
    is_exit_slot = ((dow == dia_salida) & (hour == hora_salida)).astype(int)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["is_entry_slot"] = is_entry_slot
    out["is_exit_slot"] = is_exit_slot
    return out


def generate_signals(df, dia_entrada, hora_entrada, dia_salida, hora_salida, hold_max):
    idx = df.index
    n = len(idx)
    dow = idx.dayofweek.values
    hour = idx.hour.values

    entry_slot = (dow == dia_entrada) & (hour == hora_entrada)
    exit_slot = (dow == dia_salida) & (hour == hora_salida)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            forced = bars_in_trade >= hold_max
            if exit_slot[i] or forced:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_slot[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits