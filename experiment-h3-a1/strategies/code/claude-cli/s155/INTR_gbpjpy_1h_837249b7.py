import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (11, 15, "int"),
    "ret_n": (3, 20, "int"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, hora_entrada, ret_n, hold_bars):
    log_close = np.log(df["close"])
    momentum = log_close.shift(1) - log_close.shift(1 + ret_n)

    out = pd.DataFrame(index=df.index)
    out["log_close"] = log_close
    out["momentum"] = momentum
    out["hour"] = df.index.hour
    out["weekday"] = df.index.dayofweek
    return out


def generate_signals(df, hora_entrada, ret_n, hold_bars):
    idx = df.index
    log_close = np.log(df["close"])
    momentum = log_close.shift(1) - log_close.shift(1 + ret_n)

    hour = idx.hour
    weekday = idx.weekday
    is_business_day = weekday < 5
    day_key = idx.normalize()

    is_entry_hour = (hour == hora_entrada) & is_business_day & (momentum >= 0)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    day_arr = day_key.values
    entry_hour_arr = is_entry_hour.values

    in_position = False
    entry_i = -1
    entry_day = None

    for i in range(n):
        current_day = day_arr[i]

        if in_position:
            bars_held = i - entry_i
            day_changed = current_day != entry_day
            if bars_held >= hold_bars or day_changed:
                exits[i] = True
                in_position = False
                entry_i = -1
                entry_day = None

        if not in_position and entry_hour_arr[i]:
            entries[i] = True
            in_position = True
            entry_i = i
            entry_day = current_day

    # Forzar cierre si el día termina sin haberse cerrado explícitamente
    # (protección adicional: si la última barra del día ya pasó, se cierra
    # en el mismo bucle anterior mediante day_changed en la siguiente barra;
    # aquí solo garantizamos que no quede una entrada sin su salida al final
    # de la serie, cerrando en la última barra disponible del día).
    if in_position:
        exits[n - 1] = True

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)

    return entries, exits