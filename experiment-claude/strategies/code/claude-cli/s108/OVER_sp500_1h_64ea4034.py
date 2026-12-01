import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 150, "int"),
    "drop_pct": (0.5, 5.0, "float"),
    "hold_max": (2, 12, "int"),
}


def _session_metrics(df, ma_n):
    close = df["close"]
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    idx = df.index
    day = idx.normalize() if hasattr(idx, "normalize") else pd.Series(idx).dt.normalize()
    day = pd.Series(day, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)  # lunes=0 ... domingo=6

    first_close_of_day = close.groupby(day).transform("first")
    day_open_ret_pct = (close - first_close_of_day) / first_close_of_day * 100.0

    return ma, day, hour, dow, day_open_ret_pct


def indicators(df, ma_n, drop_pct, hold_max):
    close = df["close"]
    ma, day, hour, dow, day_open_ret_pct = _session_metrics(df, ma_n)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dist_to_ma_pct"] = (close - ma) / ma * 100.0
    out["dow"] = dow
    out["hour"] = hour
    out["day_open_ret_pct"] = day_open_ret_pct
    out["drop_pct_param"] = drop_pct
    out["hold_max_param"] = hold_max
    return out


def generate_signals(df, ma_n, drop_pct, hold_max):
    close = df["close"]
    n = len(df)
    ma, day, hour, dow, day_open_ret_pct = _session_metrics(df, ma_n)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Ventana horaria overnight de entrada: cierre de contado US, 20:00-21:00 UTC.
    entry_hour_mask = (hour >= 20) & (hour <= 21)
    # Ventana horaria de salida: apertura de contado US del día siguiente, 13:00-14:00 UTC.
    exit_hour_mask = (hour >= 13) & (hour <= 14)

    # Solo martes, miércoles, jueves (noches limpias, sin viernes ni lunes).
    clean_dow_mask = dow.isin([1, 2, 3])

    above_ma = close > ma
    no_capitulation = day_open_ret_pct >= -drop_pct

    entry_cond = entry_hour_mask & clean_dow_mask & above_ma & no_capitulation & ma.notna()

    # Solo se toma la primera barra elegible dentro de la ventana horaria de cada día
    # (evita múltiples entradas la misma noche).
    entry_group_key = day.astype(str) + "_" + entry_hour_mask.astype(str)
    first_in_window = ~(entry_hour_mask & entry_hour_mask.shift(1, fill_value=False))
    entry_cond = entry_cond & first_in_window

    entries[entry_cond] = True

    in_position = False
    entry_i = -1

    entries_arr = entries.values
    exit_hour_arr = exit_hour_mask.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            forced = bars_held >= hold_max
            if exit_hour_arr[i] or forced:
                exits_arr[i] = True
                in_position = False
                entry_i = -1

    exits = pd.Series(exits_arr, index=df.index)

    # Evitar solapamiento: no reabrir mientras la posición sigue abierta.
    entries = entries & (~in_position_mask_from_exits(entries_arr, exits_arr))

    return entries, exits


def in_position_mask_from_exits(entries_arr, exits_arr):
    n = len(entries_arr)
    mask = np.zeros(n, dtype=bool)
    holding = False
    for i in range(n):
        if holding:
            mask[i] = True
        if entries_arr[i] and not holding:
            holding = True
        if exits_arr[i]:
            holding = False
    return mask