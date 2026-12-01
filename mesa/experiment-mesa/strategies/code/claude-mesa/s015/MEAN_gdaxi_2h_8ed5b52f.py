import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_down": (3, 8, "int"),
    "n_up_exit": (2, 7, "int"),
    "hold_max": (6, 20, "int"),
}


def _broker_hour(df):
    return df.index.hour


def indicators(df, n_down, n_up_exit, hold_max):
    close = df["close"]
    diff = close.diff()
    down_step = (diff < 0).astype(int)
    up_step = (diff > 0).astype(int)

    # Racha de cierres a la baja terminando en cada barra (continuo)
    down_streak = pd.Series(0, index=df.index, dtype=float)
    up_streak = pd.Series(0, index=df.index, dtype=float)

    ds = 0
    us = 0
    down_vals = np.empty(len(df))
    up_vals = np.empty(len(df))
    diff_arr = diff.values
    for i in range(len(df)):
        d = diff_arr[i]
        if np.isnan(d):
            ds = 0
            us = 0
        elif d < 0:
            ds += 1
            us = 0
        elif d > 0:
            us += 1
            ds = 0
        else:
            ds = 0
            us = 0
        down_vals[i] = ds
        up_vals[i] = us

    down_streak = pd.Series(down_vals, index=df.index)
    up_streak = pd.Series(up_vals, index=df.index)

    broker_hour = pd.Series(_broker_hour(df), index=df.index)

    out = pd.DataFrame({
        "down_streak": down_streak,
        "up_streak": up_streak,
        "broker_hour": broker_hour,
        "n_down_threshold": float(n_down),
        "n_up_exit_threshold": float(n_up_exit),
        "hold_max_bars": float(hold_max),
    })
    return out


def generate_signals(df, n_down, n_up_exit, hold_max):
    close = df["close"]
    n = len(df)
    ind = indicators(df, n_down, n_up_exit, hold_max)
    down_streak = ind["down_streak"].values
    up_streak = ind["up_streak"].values
    hour = ind["broker_hour"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for t in range(n):
        if in_position:
            bars_since_entry += 1
            # evaluar si ESTA barra (t) completa n_up_exit cierres consecutivos al alza
            completed_up = up_streak[t] >= n_up_exit
            hold_expired = bars_since_entry >= hold_max

            if completed_up or hold_expired:
                # salida en la apertura de la barra siguiente a t -> t+1
                exit_idx = t + 1
                if exit_idx < n:
                    if hour[exit_idx] == 0:
                        # se desplaza a la barra de las 02:00 -> t+2 (asumiendo barras 2h consecutivas)
                        exit_idx2 = exit_idx + 1
                        if exit_idx2 < n and hour[exit_idx2] == 2:
                            exits[exit_idx2] = True
                            in_position = False
                            bars_since_entry = 0
                        elif exit_idx2 < n:
                            # si no coincide con las 02:00 exacto, se ejecuta ahi igual como fallback
                            exits[exit_idx2] = True
                            in_position = False
                            bars_since_entry = 0
                    else:
                        exits[exit_idx] = True
                        in_position = False
                        bars_since_entry = 0
            continue

        # buscar entrada solo si no hay posicion abierta
        if not in_position:
            if 10 <= hour[t] <= 18:
                if down_streak[t] >= n_down:
                    entry_idx = t + 1
                    if entry_idx < n:
                        eh = hour[entry_idx]
                        if eh != 0 and 10 <= eh <= 18:
                            entries[entry_idx] = True
                            in_position = True
                            bars_since_entry = 0
                        # si cae fuera del rango o es hora 0, se descarta (no se difiere)

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s