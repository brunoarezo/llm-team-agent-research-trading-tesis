import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ret_min": (0.0, 1.0, "float"),          # retorno mínimo de la sesión (close vs open del día), en %
    "pos_min": (0.5, 0.9, "float"),          # posición mínima del cierre dentro del rango del día (tercio superior ~0.667)
    "session_close_hour": (14, 20, "int"),   # hora de la barra que se considera cierre de la sesión europea
    "session_open_hour": (7, 11, "int"),     # hora de la barra que se considera apertura de la sesión europea siguiente
    "salida_barras": (1, 10, "int"),         # nº máximo de barras a mantener si no aparece la apertura siguiente
}


def indicators(df, ret_min, pos_min, session_close_hour, session_open_hour, salida_barras):
    day = pd.Series(df.index.date, index=df.index)

    day_open = df.groupby(day)["open"].transform("first")
    day_high_cum = df.groupby(day)["high"].cummax()
    day_low_cum = df.groupby(day)["low"].cummin()

    day_return_pct = (df["close"] - day_open) / day_open * 100.0

    rng = day_high_cum - day_low_cum
    rng_safe = rng.where(rng > 0)
    pos_in_range = (df["close"] - day_low_cum) / rng_safe

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["day_high_cum"] = day_high_cum
    out["day_low_cum"] = day_low_cum
    out["day_return_pct"] = day_return_pct
    out["pos_in_range"] = pos_in_range
    out["hour"] = df.index.hour.values

    return out


def generate_signals(df, ret_min, pos_min, session_close_hour, session_open_hour, salida_barras):
    ind = indicators(df, ret_min, pos_min, session_close_hour, session_open_hour, salida_barras)

    hour = pd.Series(df.index.hour.values, index=df.index)
    is_close_bar = (hour == session_close_hour)
    is_open_bar = (hour == session_open_hour)

    entry_condition = (
        is_close_bar
        & (ind["day_return_pct"] > ret_min)
        & (ind["pos_in_range"] >= pos_min)
    ).fillna(False)

    entries_arr = entry_condition.to_numpy()
    open_bar_arr = is_open_bar.fillna(False).to_numpy()

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if open_bar_arr[i] or bars_held >= salida_barras:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits