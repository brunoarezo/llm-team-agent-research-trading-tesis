import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "hora_entrada": (0, 20, "int"),
    "ultimas_n": (2, 12, "int"),
    "hold_bars": (2, 20, "int"),
}


def _target_day_after_hour_mask(df, dia_semana, hora_entrada):
    dow = df.index.dayofweek
    hour = df.index.hour
    return (dow == int(dia_semana)) & (hour > int(hora_entrada))


def indicators(df, dia_semana, hora_entrada, ultimas_n, hold_bars):
    close = df["close"]

    ret_n = close.pct_change(int(ultimas_n))

    high_max_prev = df["high"].rolling(int(ultimas_n)).max().shift(1)

    target_slot = _target_day_after_hour_mask(df, dia_semana, hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["high_max_prev_n"] = high_max_prev
    out["target_slot"] = target_slot.astype(float)
    out["bars_since_entry"] = np.nan

    return out


def generate_signals(df, dia_semana, hora_entrada, ultimas_n, hold_bars):
    close = df["close"]
    n = int(ultimas_n)
    hb = int(hold_bars)

    ret_n = close.pct_change(n)
    high_max_prev_n = df["high"].rolling(n).max().shift(1)

    target_slot = _target_day_after_hour_mask(df, dia_semana, hora_entrada)
    pullback_ok = ret_n <= 0

    entries = (target_slot & pullback_ok).fillna(False)

    n_rows = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    high_ref_arr = high_max_prev_n.to_numpy()

    exits_arr = np.zeros(n_rows, dtype=bool)

    in_position = False
    bars_held = 0
    entry_high_ref = np.nan

    for i in range(n_rows):
        if in_position:
            bars_held += 1
            breakout = (not np.isnan(entry_high_ref)) and (close_arr[i] > entry_high_ref)
            time_up = bars_held >= hb
            if breakout or time_up:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_high_ref = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0
            entry_high_ref = high_ref_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits