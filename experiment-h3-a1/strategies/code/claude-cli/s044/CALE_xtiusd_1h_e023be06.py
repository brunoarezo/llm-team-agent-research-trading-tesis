import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow": (0, 4, "int"),
    "hour": (0, 23, "int"),
    "j": (1, 10, "int"),
    "hold_bars": (1, 12, "int"),
}


def _pre_window(df, dow, hour):
    idx = df.index
    return (idx.dayofweek == dow) & (idx.hour == hour)


def indicators(df, dow, hour, j, hold_bars):
    close = df["close"]

    ret_j = close.pct_change(j)

    pre_window = _pre_window(df, dow, hour).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_j"] = ret_j
    out["pre_window"] = pre_window
    return out


def generate_signals(df, dow, hour, j, hold_bars):
    close = df["close"]
    n = len(df)

    ret_j = close.pct_change(j)
    pre_window = _pre_window(df, dow, hour)

    entries = pre_window & (ret_j < 0)
    entries = entries.fillna(False)

    entry_positions = np.where(entries.values)[0]
    exits = pd.Series(False, index=df.index)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits