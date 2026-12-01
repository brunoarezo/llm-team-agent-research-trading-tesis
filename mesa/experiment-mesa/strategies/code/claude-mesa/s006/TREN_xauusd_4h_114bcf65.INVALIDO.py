import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_push": (4, 20, "int"),
    "w_gap": (3, 24, "int"),
    "hold": (12, 40, "int"),
    "w_stop": (2, 14, "int"),
}


def indicators(df, w_push, w_gap, hold, w_stop):
    close = df["close"]

    # Umbral de "empujon": maximo de cierres de las w_push barras PREVIAS
    # (no incluye la barra actual, por eso el shift(1)).
    push_threshold = close.rolling(window=w_push, min_periods=w_push).max().shift(1)

    # Marca si la barra actual es un empujon (cierre por encima del techo previo).
    is_push = (close > push_threshold).astype(float)
    is_push[push_threshold.isna()] = np.nan

    # Cuenta cuantos empujones hubo en las w_gap barras previas (excluye la actual):
    # expone de forma continua la disponibilidad de un "primer empujon" dentro
    # de la ventana de busqueda que usa generate_signals.
    push_count_recent = is_push.fillna(0.0).rolling(window=w_gap, min_periods=1).sum().shift(1)

    # Umbral de stop: minimo de cierres de las w_stop barras inmediatamente
    # anteriores a la barra evaluada (tampoco incluye la actual).
    stop_threshold = close.rolling(window=w_stop, min_periods=w_stop).min().shift(1)

    # Barras transcurridas "disponibles" para el hold, solo como referencia continua.
    hold_ref = pd.Series(float(hold), index=df.index)

    out = pd.DataFrame(
        {
            "push_threshold": push_threshold,
            "is_push": is_push,
            "push_count_recent_wgap": push_count_recent,
            "stop_threshold": stop_threshold,
            "hold_ref": hold_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_push, w_gap, hold, w_stop):
    close = df["close"]
    n = len(df)

    push_threshold = close.rolling(window=w_push, min_periods=w_push).max().shift(1)
    is_push = (close > push_threshold).fillna(False).to_numpy()

    stop_threshold = close.rolling(window=w_stop, min_periods=w_stop).min().shift(1).to_numpy()

    close_arr = close.to_numpy()

    if hasattr(df.index, "hour"):
        hours = df.index.hour.to_numpy()
    else:
        hours = np.full(n, -1)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    exit_pending = False

    for t in range(n):
        if in_position:
            if exit_pending:
                # La condicion de salida cayo en una barra de 00:00: se ejecuta
                # al cierre de esta barra (la siguiente disponible).
                exits[t] = True
                in_position = False
                exit_pending = False
                continue

            bars_since_entry = t - entry_idx
            cond_hold = bars_since_entry >= hold
            st = stop_threshold[t]
            cond_stop = (not np.isnan(st)) and (close_arr[t] < st)

            if cond_hold or cond_stop:
                if hours[t] == 0:
                    exit_pending = True
                else:
                    exits[t] = True
                    in_position = False
            continue

        # No hay posicion abierta: evaluar entrada.
        if hours[t] == 0:
            continue  # señal en barra de medianoche: se ignora, no se arrastra.

        if not is_push[t]:
            continue

        lo = max(0, t - w_gap)
        hi = t - 2
        if hi < lo:
            continue

        p_found = -1
        for p in range(hi, lo - 1, -1):
            if is_push[p]:
                p_found = p
                break

        if p_found < 0:
            continue

        # Ningun cierre intermedio (p+1 .. t-1) devolvio el cierre del primer
        # empujon. Dado hi = t-2 >= p_found, esta ventana siempre tiene >=1 barra.
        window = close_arr[p_found + 1 : t]
        if window.size == 0 or window.min() >= close_arr[p_found]:
            entries[t] = True
            in_position = True
            entry_idx = t

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s