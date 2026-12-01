import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "ret_bars": (1, 4, "int"),
    "hold_bars": (1, 8, "int"),
    "dia_filtro": (0, 2, "int"),
    "hora_europa": (4, 9, "int"),
}


def indicators(df, hora_entrada, ret_bars, hold_bars, dia_filtro, hora_europa):
    close = df["close"]
    ret = close.pct_change(ret_bars)

    hours = df.index.hour
    weekday = df.index.dayofweek

    is_entry_hour = pd.Series(hours == hora_entrada, index=df.index)

    if dia_filtro == 0:
        dia_ok = pd.Series(weekday <= 4, index=df.index)
    elif dia_filtro == 1:
        dia_ok = pd.Series((weekday >= 0) & (weekday <= 2), index=df.index)
    else:
        dia_ok = pd.Series((weekday >= 1) & (weekday <= 3), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["dia_ok"] = dia_ok.astype(float)
    out["hour"] = hours
    return out


def generate_signals(df, hora_entrada, ret_bars, hold_bars, dia_filtro, hora_europa):
    ind = indicators(df, hora_entrada, ret_bars, hold_bars, dia_filtro, hora_europa)

    close = df["close"]
    ret = close.pct_change(ret_bars)

    hours = df.index.hour
    weekday = df.index.dayofweek

    is_entry_hour = hours == hora_entrada

    if dia_filtro == 0:
        dia_ok = weekday <= 4
    elif dia_filtro == 1:
        dia_ok = (weekday >= 0) & (weekday <= 2)
    else:
        dia_ok = (weekday >= 1) & (weekday <= 3)

    entries = pd.Series(
        is_entry_hour & dia_ok & (ret.values < 0),
        index=df.index,
    ).fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.values)

    for idx in entry_idx:
        max_j = min(idx + hold_bars, n - 1)
        target_j = None
        for j in range(idx + 1, max_j + 1):
            if hours[j] == hora_europa:
                target_j = j
                break
        if target_j is None:
            target_j = max_j
        if target_j > idx:
            exit_arr[target_j] = True
        elif idx == n - 1:
            pass

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits