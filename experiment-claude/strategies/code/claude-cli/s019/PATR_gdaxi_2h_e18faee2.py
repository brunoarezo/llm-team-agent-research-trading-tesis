import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 18, "int"),
    "umbral_debil": (0.2, 3.0, "float"),
    "hora_salida": (7, 15, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, hora_entrada, umbral_debil, hora_salida, hold_bars):
    idx = df.index
    weekday = idx.dayofweek
    hour = idx.hour

    day_key = idx.normalize()
    day_open = df.groupby(day_key)["open"].transform("first")
    prev_close = df["close"].shift(1)

    ret_friday_so_far = (prev_close - day_open) / day_open * 100.0

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday
    out["hour"] = hour
    out["day_open"] = day_open
    out["ret_friday_so_far"] = ret_friday_so_far
    return out


def generate_signals(df, hora_entrada, umbral_debil, hora_salida, hold_bars):
    ind = indicators(df, hora_entrada, umbral_debil, hora_salida, hold_bars)

    weekday = ind["weekday"]
    hour = ind["hour"]
    ret_friday_so_far = ind["ret_friday_so_far"]

    is_friday = weekday == 4
    is_monday = weekday == 0

    entries = is_friday & (hour >= hora_entrada) & (ret_friday_so_far < -umbral_debil)
    entries = entries.fillna(False).astype(bool)

    exit_por_hora = is_monday & (hour >= hora_salida)
    exit_por_hold = entries.shift(hold_bars, fill_value=False)

    exits = (exit_por_hora | exit_por_hold).fillna(False).astype(bool)

    return entries, exits