import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),
    "n_filtro": (5, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "max_dias_stop": (1, 3, "int"),
}


def indicators(df, dia_objetivo, n_filtro, hold_bars, max_dias_stop):
    sma_filtro = df["close"].rolling(window=n_filtro, min_periods=n_filtro).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)

    is_first_bar_of_day = (dow != dow.shift(1)).astype(float)
    is_target_day = (dow == dia_objetivo).astype(float)

    close_prev = df["close"].shift(1)
    below_filtro = (close_prev < sma_filtro.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_filtro"] = sma_filtro
    out["dow"] = dow.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day
    out["is_target_day"] = is_target_day
    out["below_filtro"] = below_filtro
    return out


def generate_signals(df, dia_objetivo, n_filtro, hold_bars, max_dias_stop):
    ind = indicators(df, dia_objetivo, n_filtro, hold_bars, max_dias_stop)

    dow = df.index.dayofweek
    dow_series = pd.Series(dow, index=df.index)
    is_first_bar_of_day = (dow_series != dow_series.shift(1))
    is_target_day = (dow_series == dia_objetivo)

    close_prev = df["close"].shift(1)
    sma_prev = ind["sma_filtro"].shift(1)
    below_filtro = close_prev < sma_prev

    entries = (is_first_bar_of_day & is_target_day & below_filtro).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    # Tiempo de corte adicional: al cierre del día siguiente al de entrada
    # (si hold_bars excede esa jornada, se limita el hold efectivo ahí).
    dow_arr = dow_series.to_numpy()

    in_position = False
    entry_idx = -1
    entry_day = -1
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            # cuenta cuantos "cambios de dia" han ocurrido desde la entrada
            dias_transcurridos = 0
            # recomputamos dias transcurridos de forma barata usando dow changes
            # contamos cambios de dia entre entry_idx+1 .. i
            # (se hace de forma incremental abajo, no aqui, ver bloque siguiente)
            pass

        if entries_arr[i] and not in_position:
            in_position = True
            entry_idx = i
            entry_day = dow_arr[i]
            bars_in_pos = 0
            dias_desde_entrada = 0

        if in_position and i > entry_idx:
            bars_in_pos = i - entry_idx
            # dias distintos transcurridos desde la barra de entrada
            dias_desde_entrada = int(
                (dow_series.iloc[entry_idx + 1:i + 1] != dow_series.shift(1).iloc[entry_idx + 1:i + 1]).sum()
            ) if False else None

    # Implementación vectorizable y robusta del conteo de "dias transcurridos":
    # marcamos cada inicio de dia con un id incremental y comparamos ids.
    day_id = is_first_bar_of_day.cumsum().to_numpy()

    in_position = False
    entry_idx = -1
    entry_day_id = -1
    exits_list = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_day_id = day_id[i]
            continue

        if in_position:
            bars_elapsed = i - entry_idx
            days_elapsed = day_id[i] - entry_day_id
            hit_hold = bars_elapsed >= hold_bars
            hit_time_stop = days_elapsed >= max_dias_stop
            if hit_hold or hit_time_stop:
                exits_list[i] = True
                in_position = False
                entry_idx = -1
                entry_day_id = -1

    exits = pd.Series(exits_list, index=df.index)

    return entries, exits