import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (1, 3, "int"),
    "entry_hour": (0, 23, "int"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (2, 40, "int"),
}


def indicators(df, entry_dow, entry_hour, ma_n, hold_bars):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_slot = (dow == int(entry_dow)) & (hour == int(entry_hour))
    above_ma = close > ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dow"] = dow
    out["hour"] = hour
    out["is_slot"] = is_slot.astype(float)
    out["above_ma"] = above_ma.astype(float)

    return out


def generate_signals(df, entry_dow, entry_hour, ma_n, hold_bars):
    close = df["close"]
    n = len(df)

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_slot = (dow == int(entry_dow)) & (hour == int(entry_hour))
    above_ma = close > ma

    entries = (is_slot & above_ma).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)

    hold = int(hold_bars)
    max_wait = 7 * 24  # una semana en barras horarias: tope de salida forzada

    for i in entry_idx:
        planned_exit = i + hold
        forced_exit = i + max_wait
        exit_pos = min(planned_exit, forced_exit)
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits