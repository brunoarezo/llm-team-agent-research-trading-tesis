import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (14, 22, "int"),
    "hora_salida": (6, 14, "int"),
    "vol_n": (5, 40, "int"),
    "vol_pct": (0.50, 0.95, "float"),
    "hold_max": (20, 80, "int"),
}


def _realized_range(df, vol_n):
    high_n = df["high"].rolling(vol_n, min_periods=vol_n).max()
    low_n = df["low"].rolling(vol_n, min_periods=vol_n).min()
    return (high_n - low_n) / df["close"]


def indicators(df, hora_cierre, hora_salida, vol_n, vol_pct, hold_max):
    hour = df.index.hour
    dow = df.index.dayofweek

    rng = _realized_range(df, vol_n)
    rng_rank = rng.rolling(vol_n * 10, min_periods=vol_n * 2).rank(pct=True)

    is_friday_close_bar = pd.Series(
        (dow == 4) & (hour <= hora_cierre), index=df.index
    )
    is_monday_exit_bar = pd.Series(
        (dow == 0) & (hour <= hora_salida), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["realized_range"] = rng
    out["realized_range_rank"] = rng_rank
    out["is_friday_pre_close"] = is_friday_close_bar.astype(float)
    out["is_monday_pre_exit"] = is_monday_exit_bar.astype(float)
    return out


def generate_signals(df, hora_cierre, hora_salida, vol_n, vol_pct, hold_max):
    ind = indicators(df, hora_cierre, hora_salida, vol_n, vol_pct, hold_max)
    n = len(df)
    idx = df.index

    hour = idx.hour
    dow = idx.dayofweek

    # Última barra del viernes con hora <= hora_cierre: la última de cada
    # bloque contiguo que cumple la condición horaria dentro del viernes.
    friday_ok = (dow == 4) & (hour <= hora_cierre)
    friday_ok_arr = friday_ok.to_numpy()
    is_last_of_block = np.zeros(n, dtype=bool)
    for i in range(n):
        if not friday_ok_arr[i]:
            continue
        if i == n - 1:
            is_last_of_block[i] = True
        else:
            same_day_next = idx[i + 1].date() == idx[i].date()
            next_ok = friday_ok_arr[i + 1] if same_day_next else False
            is_last_of_block[i] = not next_ok

    low_vol = (ind["realized_range_rank"] <= vol_pct).to_numpy()

    entries_arr = is_last_of_block & low_vol
    entries = pd.Series(entries_arr, index=idx)

    # Salida: primera barra del lunes (o primer día hábil siguiente) con
    # hora <= hora_salida. Si no aparece dentro de hold_max barras, salida
    # forzada en esa barra límite.
    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.where(entries_arr)[0]

    monday_ok = (dow == 0) & (hour <= hora_salida)
    monday_ok_arr = monday_ok.to_numpy()

    for pos in entry_positions:
        limit = min(pos + hold_max, n - 1)
        exit_pos = None
        # Buscar la primera barra de "primer día hábil siguiente" con
        # hora <= hora_salida, empezando tras la entrada.
        for j in range(pos + 1, limit + 1):
            if monday_ok_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            # No hubo barra de lunes válida dentro de la ventana: salida
            # forzada en el límite de hold_max barras.
            exit_pos = limit
        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits