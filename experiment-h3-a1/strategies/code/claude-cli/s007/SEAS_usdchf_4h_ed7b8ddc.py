import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (1, 3, "int"),
    "entry_hour": (0, 20, "int"),
    "exit_dow": (3, 5, "int"),
    "ma_len": (10, 100, "int"),
    "max_hold": (10, 60, "int"),
}


def indicators(df, entry_dow, entry_hour, exit_dow, ma_len, max_hold):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_entry_slot = (dow == entry_dow) & (hour >= entry_hour)
    is_exit_slot = (dow == exit_dow) & (hour >= entry_hour * 0 + 0) & (hour >= 0)
    is_exit_slot = (dow == exit_dow) & (hour >= _exit_hour_from_entry(entry_hour))

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_vs_ma"] = close - ma
    out["dow"] = dow
    out["hour"] = hour
    out["is_entry_slot"] = is_entry_slot.astype(float)
    out["is_exit_slot"] = is_exit_slot.astype(float)
    return out


def _exit_hour_from_entry(entry_hour):
    # La hora de salida reutiliza entry_hour como referencia horaria
    # (no introduce un parámetro nuevo, solo reordena el existente).
    return entry_hour


def generate_signals(df, entry_dow, entry_hour, exit_dow, ma_len, max_hold):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    exit_hour = _exit_hour_from_entry(entry_hour)

    entry_slot = (dow == entry_dow) & (hour >= entry_hour)
    exit_slot = (dow == exit_dow) & (hour >= exit_hour)

    regime_ok = close > ma

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_slot_arr = entry_slot.to_numpy()
    exit_slot_arr = exit_slot.to_numpy()
    regime_ok_arr = regime_ok.to_numpy()

    in_position = False
    bars_in_position = 0
    prev_entry_slot_active = False
    prev_exit_slot_active = False

    for i in range(n):
        curr_entry_slot = entry_slot_arr[i]
        curr_exit_slot = exit_slot_arr[i]

        entry_edge = curr_entry_slot and not prev_entry_slot_active
        exit_edge = curr_exit_slot and not prev_exit_slot_active

        if in_position:
            bars_in_position += 1
            force_exit = bars_in_position >= max_hold
            if exit_edge or force_exit:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_edge and regime_ok_arr[i] and not np.isnan(ma.to_numpy()[i]):
                entries[i] = True
                in_position = True
                bars_in_position = 0

        prev_entry_slot_active = curr_entry_slot
        prev_exit_slot_active = curr_exit_slot

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits