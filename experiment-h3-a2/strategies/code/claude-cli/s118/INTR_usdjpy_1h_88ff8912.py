import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "hora_salida": (0, 5, "int"),
    "filtro_n": (2, 12, "int"),
    "umbral_ret": (0.1, 2.0, "float"),
    "hold_max": (2, 8, "int"),
}


def indicators(df, hora_entrada, hora_salida, filtro_n, umbral_ret, hold_max):
    close = df["close"]
    ret_pct = close.pct_change(filtro_n) * 100.0

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == hora_entrada, index=df.index)
    is_exit_hour = pd.Series(hour == hora_salida, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_n_pct"] = ret_pct
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_exit_hour"] = is_exit_hour.astype(float)
    return out


def generate_signals(df, hora_entrada, hora_salida, filtro_n, umbral_ret, hold_max):
    close = df["close"]
    n = len(df)

    ret_pct = close.pct_change(filtro_n) * 100.0
    hour = df.index.hour

    is_entry_hour = (hour == hora_entrada)
    is_exit_hour = (hour == hora_salida)

    not_severe_drop = ret_pct > (-umbral_ret)
    not_severe_drop = not_severe_drop.fillna(False)

    entries = pd.Series(is_entry_hour & not_severe_drop.values, index=df.index)

    exits = np.zeros(n, dtype=bool)
    in_position = False
    bars_held = 0

    entry_arr = entries.values
    exit_hour_arr = is_exit_hour

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_hour_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue

        if entry_arr[i] and not in_position:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits