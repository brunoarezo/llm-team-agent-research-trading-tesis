import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 15, "int"),
    "hold_bars": (1, 6, "int"),
    "hora_fin_sesion": (14, 16, "int"),
    "dias_max": (1, 3, "int"),
}


def indicators(df, hora_entrada, hold_bars, hora_fin_sesion, dias_max):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    dias_validos = pd.Series(0, index=idx, dtype=float)
    dias_validos[(dow >= 1) & (dow <= dias_max + 1)] = 1.0

    es_hora_entrada = (hour == hora_entrada).astype(float)
    es_fin_sesion = (hour >= hora_fin_sesion).astype(float)

    out = pd.DataFrame(
        {
            "dow": dow.astype(float),
            "hour": hour.astype(float),
            "dias_validos": dias_validos,
            "es_hora_entrada": es_hora_entrada,
            "es_fin_sesion": es_fin_sesion,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, hold_bars, hora_fin_sesion, dias_max):
    ind = indicators(df, hora_entrada, hold_bars, hora_fin_sesion, dias_max)

    entries = (ind["dias_validos"] == 1.0) & (ind["es_hora_entrada"] == 1.0)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    dates = df.index.date
    fin_sesion_arr = ind["es_fin_sesion"].to_numpy()

    for pos in entry_positions:
        target = pos + hold_bars
        entry_date = dates[pos]

        exit_pos = None
        limit = min(target, n - 1)
        for j in range(pos + 1, limit + 1):
            if dates[j] != entry_date:
                exit_pos = j - 1 if j - 1 > pos else j
                break
            if fin_sesion_arr[j] == 1.0:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = min(target, n - 1)
            if exit_pos <= pos:
                exit_pos = min(pos + 1, n - 1)

        if exit_pos > pos:
            exits.iloc[exit_pos] = True
        elif pos == n - 1:
            exits.iloc[pos] = True

    return entries, exits