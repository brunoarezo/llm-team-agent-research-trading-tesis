import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_viernes": (14, 23, "int"),
    "umbral_debilidad": (-120, 10, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_viernes, umbral_debilidad, hold_bars):
    close = df["close"]
    dow = df.index.dayofweek  # 4 = viernes, 0 = lunes
    hour = df.index.hour

    is_friday = pd.Series(dow == 4, index=df.index)
    is_monday = pd.Series(dow == 0, index=df.index)

    # Precio de apertura de la sesion de viernes (primera barra de cada
    # viernes), propagado hacia adelante solo dentro del mismo dia de viernes.
    friday_session_id = (is_friday & (hour == df.index[0].hour if False else True))
    # Usamos la fecha (dia) para agrupar la sesion del viernes.
    day_key = df.index.normalize()
    friday_day_key = day_key.where(is_friday)

    # Primer close disponible de cada viernes (apertura de referencia de la sesion).
    first_close_of_day = close.groupby(day_key).transform("first")

    # Retorno acumulado de la sesion del viernes hasta la barra actual, en bps.
    session_return_bps = (close / first_close_of_day - 1.0) * 10000.0
    session_return_bps = session_return_bps.where(is_friday)

    out = pd.DataFrame(index=df.index)
    out["is_friday"] = is_friday
    out["is_monday"] = is_monday
    out["hour"] = hour
    out["session_return_bps"] = session_return_bps
    out["friday_day_key"] = friday_day_key.astype("int64", errors="ignore") if False else friday_day_key
    return out


def generate_signals(df, hora_viernes, umbral_debilidad, hold_bars):
    ind = indicators(df, hora_viernes, umbral_debilidad, hold_bars)

    is_friday = ind["is_friday"]
    is_monday = ind["is_monday"]
    hour = ind["hour"]
    session_return_bps = ind["session_return_bps"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Entrada: barra del viernes a la hora objetivo, con debilidad suficiente
    # ya materializada en la sesion (retorno <= umbral, que es negativo o cero).
    entry_mask = (
        is_friday
        & (hour == hora_viernes)
        & session_return_bps.notna()
        & (session_return_bps <= umbral_debilidad)
    )
    entries = entry_mask

    # Salida: hold_bars barras despues de la primera barra de la reapertura
    # del lunes (la primera barra con dow == lunes tras cada entrada).
    is_monday_arr = is_monday.to_numpy()
    entries_arr = entries.to_numpy()
    exit_arr = np.zeros(n, dtype=bool)

    # Indice de la primera barra de lunes para cada posicion del array,
    # buscado hacia adelante desde cada entrada.
    monday_positions = np.flatnonzero(is_monday_arr)

    for idx in np.flatnonzero(entries_arr):
        # Buscar la primera barra de lunes estrictamente posterior a la entrada.
        pos_in_monday = np.searchsorted(monday_positions, idx, side="right")
        if pos_in_monday >= len(monday_positions):
            continue
        monday_open_idx = monday_positions[pos_in_monday]
        exit_idx = monday_open_idx + hold_bars
        if exit_idx < n:
            exit_arr[exit_idx] = True
        else:
            exit_arr[n - 1] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits