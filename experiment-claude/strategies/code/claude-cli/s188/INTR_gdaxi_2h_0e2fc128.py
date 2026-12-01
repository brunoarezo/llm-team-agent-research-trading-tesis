import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (8, 20, "int"),
    "n_barras_sesion": (2, 8, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, dia_entrada, hora_entrada, n_barras_sesion, hold_bars):
    close = df["close"]

    prev_close = close.shift(1)
    prev_session_close = close.shift(1 + int(round(n_barras_sesion)))
    session_return = prev_close - prev_session_close

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    target_day = int(round(dia_entrada))
    target_hour = int(round(hora_entrada))

    is_target_day = (weekday == target_day).astype(float)
    is_target_hour = (hour == target_hour).astype(float)

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["weekday"] = weekday
    out["hour"] = hour
    out["is_target_day"] = is_target_day
    out["is_target_hour"] = is_target_hour
    out["hold_bars"] = float(int(round(hold_bars)))

    return out


def generate_signals(df, dia_entrada, hora_entrada, n_barras_sesion, hold_bars):
    close = df["close"]
    n = len(df)

    prev_close = close.shift(1)
    prev_session_close = close.shift(1 + int(round(n_barras_sesion)))
    session_return = prev_close - prev_session_close

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    target_day = int(round(dia_entrada))
    target_hour = int(round(hora_entrada))

    is_target_day = weekday == target_day
    is_target_hour = hour == target_hour
    prev_session_negative = session_return < 0

    entries = (is_target_day & is_target_hour & prev_session_negative).fillna(False)

    hb = int(round(hold_bars))
    exit_arr = np.zeros(n, dtype=bool)
    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        exit_pos = pos + hb
        if exit_pos < n:
            exit_arr[exit_pos] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits