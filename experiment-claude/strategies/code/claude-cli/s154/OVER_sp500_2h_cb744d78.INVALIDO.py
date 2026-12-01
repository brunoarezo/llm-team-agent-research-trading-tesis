import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (0, 23, "int"),
    "hora_apertura": (0, 23, "int"),
    "ret_min": (-0.02, 0.02, "float"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, hora_cierre, hora_apertura, ret_min, hold_max):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.normalize(), index=idx)

    is_close_bar = (hour == hora_cierre)
    is_open_bar = (hour == hora_apertura)

    # Open de la primera barra de la sesion de contado, propagado hacia
    # adelante dentro del mismo dia calendario. ffill solo usa informacion
    # de barras anteriores (o la propia), nunca de barras futuras.
    open_of_day = df["open"].where(is_open_bar).groupby(date).ffill()

    session_ret = (df["close"] - open_of_day) / open_of_day

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    out["open_of_day"] = open_of_day
    out["session_ret"] = session_ret
    return out


def generate_signals(df, hora_cierre, hora_apertura, ret_min, hold_max):
    ind = indicators(df, hora_cierre, hora_apertura, ret_min, hold_max)

    close_bar = ind["is_close_bar"] >= 0.5
    open_bar = ind["is_open_bar"] >= 0.5
    session_ret = ind["session_ret"]

    candidate_entry = close_bar & session_ret.notna() & (session_ret >= ret_min)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    candidate_entry_arr = candidate_entry.to_numpy()
    open_bar_arr = open_bar.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if open_bar_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
        else:
            if candidate_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits