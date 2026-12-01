import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (6, 10, "int"),
    "hold_bars": (8, 20, "int"),
    "stop_n": (3, 15, "int"),
}


def indicators(df, hora_entrada, hold_bars, stop_n):
    dow = df.index.dayofweek.to_series(index=df.index)
    hour = df.index.hour.to_series(index=df.index)

    es_lunes = (dow == 0).astype(int)
    es_hora_entrada = (hour == hora_entrada).astype(int)

    min_stop = df["low"].rolling(window=stop_n, min_periods=stop_n).min()

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["es_lunes"] = es_lunes
    out["es_hora_entrada"] = es_hora_entrada
    out["min_stop_prev"] = min_stop.shift(1)
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_entrada, hold_bars, stop_n):
    dow = df.index.dayofweek.to_series(index=df.index)
    hour = df.index.hour.to_series(index=df.index)

    entries = (dow == 0) & (hour == hora_entrada)

    min_stop_prev = df["low"].rolling(window=stop_n, min_periods=stop_n).min().shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    stop_vals = min_stop_prev.to_numpy()

    in_position = False
    exit_target = -1
    stop_level = np.nan

    for i in range(n):
        if not in_position and i in entry_idx:
            in_position = True
            exit_target = i + hold_bars
            stop_level = stop_vals[i]
            continue

        if in_position:
            hit_stop = (not math.isnan(stop_level)) and (close_vals[i] < stop_level)
            hit_time = i >= exit_target
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                exit_target = -1
                stop_level = np.nan

    entries = entries & ~entries.index.duplicated()
    return entries, exits