import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w_break": (4, 30, "int"),
    "w_floor": (5, 36, "int"),
    "k_lag": (1, 4, "int"),
    "w_exit": (8, 50, "int"),
    "hold_max": (40, 170, "int"),
}


def indicators(df, w_break, w_floor, k_lag, w_exit, hold_max):
    close = df["close"]
    low = df["low"]

    # Techo ordinal de cierres: maximo de los ultimos w_break cierres (incluye actual)
    c_max = close.rolling(window=w_break, min_periods=w_break).max()

    # Suelo reciente: minimo de los ultimos w_floor lows (incluye actual)
    l_rec = low.rolling(window=w_floor, min_periods=w_floor).min()

    # Suelo retardado: ventana de longitud fija w_floor, desplazada k_lag
    # ventanas completas hacia atras, sin solapar con la ventana reciente.
    # Se construye desplazando la serie de minimos moviles por k_lag * w_floor
    # barras, de modo que esa ventana ya quedo "cerrada" antes de la reciente.
    l_floor_full = low.rolling(window=w_floor, min_periods=w_floor).min()
    l_ant = l_floor_full.shift(k_lag * w_floor)

    # Minimo de los w_exit cierres ANTERIORES a la barra actual (sin incluirla)
    exit_floor = close.shift(1).rolling(window=w_exit, min_periods=w_exit).min()

    out = pd.DataFrame(
        {
            "c_max": c_max,
            "l_rec": l_rec,
            "l_ant": l_ant,
            "exit_floor": exit_floor,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_break, w_floor, k_lag, w_exit, hold_max):
    ind = indicators(df, w_break, w_floor, k_lag, w_exit, hold_max)
    close = df["close"]

    is_midnight = df.index.hour == 0

    cond_break = close >= ind["c_max"]
    cond_floor = ind["l_rec"] > ind["l_ant"]

    raw_entry = cond_break & cond_floor
    raw_entry = raw_entry & (~is_midnight)
    raw_entry = raw_entry.fillna(False)

    exit_arrastre_raw = close < ind["exit_floor"]
    exit_arrastre_raw = exit_arrastre_raw.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hour_arr = df.index.hour.values
    raw_entry_arr = raw_entry.values
    exit_arrastre_arr = exit_arrastre_raw.values

    in_position = False
    entry_idx = -1
    pending_exit = False  # salida pospuesta por caer en barra de medianoche

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            should_exit = False

            if pending_exit:
                # la salida se ejecuta ahora, en la primera barra no-medianoche
                should_exit = True
            else:
                cond_arrastre = exit_arrastre_arr[i]
                cond_tope = bars_held >= hold_max
                if cond_arrastre or cond_tope:
                    if hour_arr[i] == 0:
                        pending_exit = True
                        should_exit = False
                    else:
                        should_exit = True

            if should_exit:
                exits[i] = True
                in_position = False
                pending_exit = False
                entry_idx = -1
                # no se evalua entrada en la misma barra de salida
                continue

        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits