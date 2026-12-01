import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_day_start": (0, 4, "int"),   # 0=lunes ... 4=viernes, límite inferior del rango de días de entrada
    "entry_day_end": (0, 4, "int"),     # límite superior del rango de días de entrada
    "entry_bar_of_day": (0, 5, "int"),  # posición de la barra dentro del día (0 = primera barra de 4h del día)
    "hold_bars": (2, 30, "int"),        # barras que se mantiene la posición tras la entrada
    "stop_n": (2, 30, "int"),           # nº de barras previas a la entrada usadas para el mínimo de protección
}


def indicators(df, entry_day_start, entry_day_end, entry_bar_of_day, hold_bars, stop_n):
    idx = df.index

    weekday = pd.Series(idx.dayofweek, index=idx, name="weekday")

    day_key = idx.normalize()
    bar_of_day = (
        pd.Series(np.arange(len(df)), index=idx)
        .groupby(day_key)
        .cumcount()
        .rename("bar_of_day")
    )

    # Mínimo de las stop_n barras previas a la barra actual (causal, no incluye la barra actual)
    protective_low = df["low"].shift(1).rolling(window=int(stop_n), min_periods=int(stop_n)).min()
    protective_low = protective_low.rename("protective_low")

    out = pd.DataFrame(
        {
            "weekday": weekday,
            "bar_of_day": bar_of_day,
            "protective_low": protective_low,
        },
        index=idx,
    )
    return out


def generate_signals(df, entry_day_start, entry_day_end, entry_bar_of_day, hold_bars, stop_n):
    ind = indicators(df, entry_day_start, entry_day_end, entry_bar_of_day, hold_bars, stop_n)

    lo = int(min(entry_day_start, entry_day_end))
    hi = int(max(entry_day_start, entry_day_end))
    bar_target = int(round(entry_bar_of_day))
    hold_n = max(1, int(round(hold_bars)))

    day_ok = (ind["weekday"] >= lo) & (ind["weekday"] <= hi)
    bar_ok = ind["bar_of_day"] == bar_target
    raw_entry = (day_ok & bar_ok).fillna(False).to_numpy()

    protective_low = ind["protective_low"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            hit_stop = (not np.isnan(stop_level)) and (close[i] < stop_level)
            if bars_held >= hold_n or hit_stop:
                exits[i] = True
                in_position = False

        if (not in_position) and raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_i = i
            pl = protective_low[i]
            stop_level = pl if not np.isnan(pl) else -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s