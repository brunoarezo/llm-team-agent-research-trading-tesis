import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 15, "int"),
    "hold_bars": (2, 10, "int"),
    "tp_pct": (0.2, 2.0, "float"),
}


def indicators(df, hora_entrada, hold_bars, tp_pct):
    out = pd.DataFrame(index=df.index)
    hours = df.index.hour
    dow = df.index.dayofweek
    out["hour"] = hours
    out["dayofweek"] = dow
    out["is_weekday"] = (dow >= 0) & (dow <= 4)
    out["is_entry_hour"] = (hours == hora_entrada) & out["is_weekday"]
    return out


def generate_signals(df, hora_entrada, hold_bars, tp_pct):
    ind = indicators(df, hora_entrada, hold_bars, tp_pct)
    entries = ind["is_entry_hour"].fillna(False)

    entries = entries.copy()
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    n = len(df)
    in_position = False
    entry_idx = -1
    entry_price = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            ret = (close_arr[i] / entry_price) - 1.0
            if bars_held >= hold_bars or (ret * 100.0) >= tp_pct:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits