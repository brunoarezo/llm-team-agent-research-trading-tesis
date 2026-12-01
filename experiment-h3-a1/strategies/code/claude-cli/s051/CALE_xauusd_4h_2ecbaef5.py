import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),
    "dia_salida": (1, 4, "int"),
    "stop_atr": (0.5, 5.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_entrada, dia_salida, stop_atr, atr_n):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    atr = _atr(df, atr_n)

    week_key = pd.Series(idx.isocalendar().year.astype(str) + "-" + idx.isocalendar().week.astype(str), index=idx)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["atr"] = atr
    out["week_key"] = week_key
    return out


def generate_signals(df, hora_entrada, dia_salida, stop_atr, atr_n):
    idx = df.index
    ind = indicators(df, hora_entrada, dia_salida, stop_atr, atr_n)

    dow = ind["dow"]
    hour = ind["hour"]
    atr = ind["atr"]
    week_key = ind["week_key"]

    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    # Hora de entrada disponible más cercana (por si hora_entrada no existe exacta en la serie)
    available_hours = sorted(hour.unique().tolist())

    def closest_hour(target):
        return min(available_hours, key=lambda h: abs(h - target))

    entry_hour = closest_hour(hora_entrada)

    # Para cada semana, encontrar el primer día hábil (dow mínimo) disponible como día de entrada,
    # y usar dia_salida (acotado a los días presentes) como día de salida.
    unique_weeks = week_key.unique()

    entry_price = np.full(n, np.nan)
    stop_level = np.full(n, np.nan)
    in_position = False
    current_stop = np.nan

    pos_arr = np.arange(n)

    for wk in unique_weeks:
        week_mask = (week_key == wk).values
        if not week_mask.any():
            continue
        week_positions = pos_arr[week_mask]
        week_dows = dow.values[week_mask]
        week_hours = hour.values[week_mask]

        first_dow = week_dows.min()

        # candidatos de entrada: primer día de la semana, a la hora más cercana a hora_entrada
        entry_candidates = week_positions[(week_dows == first_dow) & (week_hours == entry_hour)]
        if len(entry_candidates) == 0:
            continue
        entry_pos = entry_candidates[0]

        # día de salida objetivo, acotado al máximo día disponible en la semana
        max_dow = week_dows.max()
        target_dow = min(dia_salida, max_dow)
        if target_dow <= first_dow:
            target_dow = min(first_dow + 1, max_dow)

        exit_candidates = week_positions[(week_dows == target_dow) & (week_hours == entry_hour) & (week_positions > entry_pos)]
        if len(exit_candidates) == 0:
            # fallback: última barra disponible de la semana después de la entrada
            later = week_positions[week_positions > entry_pos]
            if len(later) == 0:
                continue
            exit_pos = later[-1]
        else:
            exit_pos = exit_candidates[0]

        entries.iloc[entry_pos] = True
        exits.iloc[exit_pos] = True

    # Ahora aplicar salida anticipada por stop de ATR, recorriendo barra a barra
    entries_arr = entries.values.copy()
    exits_arr = exits.values.copy()
    close_arr = df["close"].values
    atr_arr = atr.values

    in_pos = False
    stop_price = np.nan

    for i in range(n):
        if not in_pos and entries_arr[i]:
            in_pos = True
            ref_atr = atr_arr[i]
            if np.isnan(ref_atr):
                ref_atr = 0.0
            stop_price = close_arr[i] - stop_atr * ref_atr
            continue

        if in_pos:
            if close_arr[i] <= stop_price:
                exits_arr[i] = True
                in_pos = False
                # anular una posible salida programada posterior duplicada de esta misma operación
                continue
            if exits_arr[i]:
                in_pos = False

    exits = pd.Series(exits_arr, index=idx)
    entries = pd.Series(entries_arr, index=idx)

    return entries, exits