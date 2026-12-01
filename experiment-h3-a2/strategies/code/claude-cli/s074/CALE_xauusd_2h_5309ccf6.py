import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 22, "int"),
    "hold_bars": (4, 16, "int"),
}

def indicators(df, hora_cierre, hold_bars):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    es_martes_jueves = dow.isin([1, 2, 3])
    es_hora_cierre = (hour == hora_cierre)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["es_martes_jueves"] = es_martes_jueves.astype(int)
    out["es_hora_cierre"] = es_hora_cierre.astype(int)
    out["senal_calendario"] = (es_martes_jueves & es_hora_cierre).astype(int)
    return out

def generate_signals(df, hora_cierre, hold_bars):
    ind = indicators(df, hora_cierre, hold_bars)

    entries = ind["senal_calendario"].astype(bool)
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]

    exit_arr = np.zeros(n, dtype=bool)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exit_arr[exit_positions] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits