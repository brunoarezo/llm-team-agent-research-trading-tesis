import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (6, 14, "int"),
    "n_prev": (2, 10, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_pct": (0.005, 0.05, "float"),
}


def indicators(df, hora_entrada, n_prev, hold_bars, stop_pct):
    close = df["close"]
    ret_prev = close.shift(1) / close.shift(1 + n_prev) - 1.0

    hour = df.index.hour
    hour_match = pd.Series(hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["hour_match"] = hour_match.astype(float)
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, n_prev, hold_bars, stop_pct):
    close = df["close"]
    n = len(df)

    ret_prev = close.shift(1) / close.shift(1 + n_prev) - 1.0
    hour = df.index.hour
    hour_match = (hour == hora_entrada)

    weak_prev = ret_prev < 0.0

    entries = pd.Series(hour_match & weak_prev.values, index=df.index)
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    close_vals = close.values

    for i in entry_idx:
        entry_price = close_vals[i]
        exit_i = min(i + hold_bars, n - 1)
        stop_hit_i = None
        for j in range(i + 1, exit_i + 1):
            if close_vals[j] < entry_price * (1.0 - stop_pct):
                stop_hit_i = j
                break
        final_i = stop_hit_i if stop_hit_i is not None else exit_i
        if final_i == i:
            final_i = min(i + 1, n - 1)
        exits.iloc[final_i] = True

    return entries, exits