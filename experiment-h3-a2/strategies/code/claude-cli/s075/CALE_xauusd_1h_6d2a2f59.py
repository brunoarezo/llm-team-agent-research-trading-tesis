import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_a": (0, 4, "int"),
    "dia_b": (0, 4, "int"),
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, dia_a, dia_b, hora_entrada, hold_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    dia_lo = min(dia_a, dia_b)
    dia_hi = max(dia_a, dia_b)

    es_dia_valido = ((dow == dia_lo) | (dow == dia_hi)).astype(float)
    es_hora_entrada = (hour == hora_entrada).astype(float)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["es_dia_valido"] = es_dia_valido
    out["es_hora_entrada"] = es_hora_entrada
    out["senal_cruda"] = es_dia_valido * es_hora_entrada
    return out


def generate_signals(df, dia_a, dia_b, hora_entrada, hold_bars):
    ind = indicators(df, dia_a, dia_b, hora_entrada, hold_bars)

    entries = ind["senal_cruda"] > 0.5
    entries = entries.reindex(df.index, fill_value=False).astype(bool)

    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = np.zeros(n, dtype=bool)

    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits[exit_pos] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits