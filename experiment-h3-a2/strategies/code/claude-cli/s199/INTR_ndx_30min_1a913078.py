import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.001, 0.02, "float"),
    "hora_entrada": (14.0, 16.5, "float"),
    "hora_salida": (9.5, 16.0, "float"),
    "hold_bars": (5, 30, "int"),
}


def _bar_time_hours(index):
    return index.hour + index.minute / 60.0


def _session_first_open(df):
    session_date = df.index.date
    first_open = (
        pd.Series(df["open"].values, index=df.index)
        .groupby(session_date)
        .transform("first")
    )
    return first_open, session_date


def indicators(df, umbral_caida, hora_entrada, hora_salida, hold_bars):
    first_open, session_date = _session_first_open(df)
    session_date_s = pd.Series(session_date, index=df.index)
    same_day_as_prev = session_date_s == session_date_s.shift(1)

    prev_close = df["close"].shift(1)
    ret_intraday = prev_close / first_open - 1.0
    ret_intraday = ret_intraday.where(same_day_as_prev)

    bar_time = pd.Series(_bar_time_hours(df.index), index=df.index)
    dist_entry_time = (bar_time - hora_entrada).abs()
    dist_exit_time = (bar_time - hora_salida).abs()

    out = pd.DataFrame(index=df.index)
    out["session_first_open"] = first_open
    out["ret_intraday"] = ret_intraday
    out["bar_time_hours"] = bar_time
    out["dist_entry_time"] = dist_entry_time
    out["dist_exit_time"] = dist_exit_time
    return out


def generate_signals(df, umbral_caida, hora_entrada, hora_salida, hold_bars):
    ind = indicators(df, umbral_caida, hora_entrada, hora_salida, hold_bars)

    half_bar = 0.251  # tolerancia (~15 min) para localizar la barra de 30min mas cercana al horario objetivo

    is_entry_bar = (ind["dist_entry_time"] <= half_bar).fillna(False).astype(bool)
    is_exit_bar = (ind["dist_exit_time"] <= half_bar).fillna(False).astype(bool)

    fell_today = ind["ret_intraday"] < -umbral_caida

    entries = (is_entry_bar & fell_today).fillna(False).astype(bool)

    exit_time_signal = is_exit_bar

    n = len(df)
    entry_positions = np.flatnonzero(entries.values)
    hold_exit_positions = entry_positions + int(hold_bars)
    valid = hold_exit_positions < n
    exit_hold_arr = np.zeros(n, dtype=bool)
    exit_hold_arr[hold_exit_positions[valid]] = True
    exit_hold_signal = pd.Series(exit_hold_arr, index=df.index)

    exits = (exit_time_signal | exit_hold_signal).astype(bool)

    return entries, exits