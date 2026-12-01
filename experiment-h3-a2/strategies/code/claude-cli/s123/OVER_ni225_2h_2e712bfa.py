import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (6, 22, "int"),
    "week_bars": (5, 60, "int"),
    "hold_bars": (1, 12, "int"),
    "umbral_retorno": (-0.05, 0.02, "float"),
}


def indicators(df, hora_cierre, week_bars, hold_bars, umbral_retorno):
    weekday = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... domingo=6
    hour = pd.Series(df.index.hour, index=df.index)

    prev_weekday = weekday.shift(1)

    # retorno cierre-a-cierre de la semana en curso, medido sobre barras ya cerradas
    week_return = df["close"] / df["close"].shift(week_bars) - 1.0

    is_friday = (weekday == 4).astype(float)
    friday_close_flag = ((weekday == 4) & (hour >= hora_cierre)).astype(float)

    # barra de reapertura: primera barra tras el corte semanal (transicion fuera de viernes)
    is_reopen = ((weekday != 4) & (prev_weekday == 4)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday.astype(float)
    out["hour"] = hour.astype(float)
    out["week_return"] = week_return
    out["is_friday"] = is_friday
    out["friday_close_flag"] = friday_close_flag
    out["is_reopen"] = is_reopen

    return out


def generate_signals(df, hora_cierre, week_bars, hold_bars, umbral_retorno):
    ind = indicators(df, hora_cierre, week_bars, hold_bars, umbral_retorno)

    friday_close_bar = ind["friday_close_flag"] > 0.5
    week_return_ok = ind["week_return"] < umbral_retorno

    entries = (friday_close_bar & week_return_ok).fillna(False)

    is_reopen = ind["is_reopen"] > 0.5
    exits = is_reopen.shift(hold_bars).fillna(False)
    exits = exits.astype(bool)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits