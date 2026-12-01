import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (12, 18, "int"),
    "ret_floor": (-0.02, 0.02, "float"),
    "hold_bars": (1, 6, "int"),
    "weekday_start": (0, 4, "int"),
    "weekday_end": (0, 4, "int"),
}


def _prev_day_session_return(df):
    # Retorno de la sesión completa de CADA día (open->close de ese mismo día).
    # Esto es un hecho ya cerrado de un día calendario concreto.
    dates = df.index.normalize()
    daily_open = df.groupby(dates)["open"].first()
    daily_close = df.groupby(dates)["close"].last()
    daily_ret = (daily_close - daily_open) / daily_open

    # Se desplaza UN día hacia adelante: el valor asociado al día D pasa a
    # ser el retorno del día D-1, ya materializado y disponible desde la
    # primera barra del día D.
    daily_ret_prev = daily_ret.shift(1)

    # Broadcast del retorno diario (ya del día previo) a cada barra intradía
    # del día correspondiente.
    prev_ret = daily_ret_prev.reindex(dates).to_numpy()
    return pd.Series(prev_ret, index=df.index)


def indicators(df, entry_hour, ret_floor, hold_bars, weekday_start, weekday_end):
    prev_day_ret = _prev_day_session_return(df)
    bar_hour = pd.Series(df.index.hour, index=df.index).astype(float)
    weekday = pd.Series(df.index.weekday, index=df.index).astype(float)

    out = pd.DataFrame(index=df.index)
    out["prev_day_ret"] = prev_day_ret
    out["bar_hour"] = bar_hour
    out["weekday"] = weekday
    return out


def generate_signals(df, entry_hour, ret_floor, hold_bars, weekday_start, weekday_end):
    ind = indicators(df, entry_hour, ret_floor, hold_bars, weekday_start, weekday_end)

    lo = min(weekday_start, weekday_end)
    hi = max(weekday_start, weekday_end)

    is_entry_hour = ind["bar_hour"] == float(entry_hour)
    is_active_day = (ind["weekday"] >= lo) & (ind["weekday"] <= hi)
    ret_ok = ind["prev_day_ret"] > ret_floor  # NaN (primer día) evalúa a False

    entries = (is_entry_hour & is_active_day & ret_ok).fillna(False)

    # Salida hold_bars barras después de la entrada, sin cruzar a la
    # jornada siguiente. Los límites de cada jornada son estructura de
    # calendario (índice de tiempo), no información de precio futura.
    dates = df.index.normalize()
    day_pos = df.groupby(dates).cumcount()
    day_size = df.groupby(dates)["close"].transform("size")
    day_last_pos = day_size - 1

    day_pos_arr = day_pos.to_numpy()
    day_last_pos_arr = day_last_pos.to_numpy()
    n = len(df)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        target_day_pos = min(day_pos_arr[pos] + hold_bars, day_last_pos_arr[pos])
        offset = int(target_day_pos - day_pos_arr[pos])
        exit_pos = pos + offset
        if exit_pos >= n:
            exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits