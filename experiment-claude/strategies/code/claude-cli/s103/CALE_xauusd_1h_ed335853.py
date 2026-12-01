import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (6, 10, "int"),
    "hold_bars": (2, 12, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, hora_entrada, hold_bars, atr_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    hour = df.index.hour
    dow = df.index.dayofweek  # lunes=0 ... domingo=6

    is_entry_hour = pd.Series(hour == hora_entrada, index=df.index)
    is_mid_week = pd.Series((dow >= 1) & (dow <= 3), index=df.index)  # martes, miércoles, jueves

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_mid_week"] = is_mid_week.astype(float)
    out["hour"] = hour
    out["dow"] = dow

    return out


def generate_signals(df, hora_entrada, hold_bars, atr_n, stop_atr):
    close = df["close"]
    ind = indicators(df, hora_entrada, hold_bars, atr_n, stop_atr)

    atr = ind["atr"]
    is_entry_hour = ind["is_entry_hour"].astype(bool)
    is_mid_week = ind["is_mid_week"].astype(bool)

    entries = is_entry_hour & is_mid_week & atr.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_price - stop_atr * entry_atr

        time_exit_i = i + hold_bars
        exit_i = None

        # Buscar salida forzosa por stop antes o en la barra de salida por tiempo.
        scan_end = min(time_exit_i, n - 1)
        for j in range(i + 1, scan_end + 1):
            if close_arr[j] <= stop_level:
                exit_i = j
                break

        if exit_i is None:
            if time_exit_i < n:
                exit_i = time_exit_i
            else:
                exit_i = n - 1

        exits.iloc[exit_i] = True

    return entries, exits