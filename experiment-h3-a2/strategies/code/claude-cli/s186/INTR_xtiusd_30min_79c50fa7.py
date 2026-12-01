import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (12, 20, "int"),
    "k": (0.3, 2.5, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, hora_inicio, k, n_atr, hold_bars, stop_atr):
    idx = df.index
    atr = _atr(df, n_atr)

    session_date = pd.Series(idx.date, index=idx)
    # apertura de la sesion americana: primera barra de cada dia (approx, 30min bars)
    first_close_of_day = df["close"].groupby(session_date).transform("first")
    ret_from_open = (df["close"] - first_close_of_day) / first_close_of_day

    hour = pd.Series(idx.hour, index=idx)
    minute = pd.Series(idx.minute, index=idx)
    is_window_hour = (hour == hora_inicio) & (minute == 0)

    atr_ratio = ret_from_open * df["close"] / atr.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["ret_from_open"] = ret_from_open
    out["atr_ratio"] = atr_ratio
    out["is_window_hour"] = is_window_hour.astype(float)
    out["threshold"] = -k
    return out


def generate_signals(df, hora_inicio, k, n_atr, hold_bars, stop_atr):
    ind = indicators(df, hora_inicio, k, n_atr, hold_bars, stop_atr)

    idx = df.index
    n = len(df)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    valid = ind["is_window_hour"].astype(bool) & ind["atr_ratio"].notna()
    condition = valid & (ind["atr_ratio"] < -k)

    entry_positions = np.where(condition.values)[0]

    close = df["close"].values
    low = df["low"].values
    atr_vals = ind["atr"].values

    used_until = -1
    for pos in entry_positions:
        entry_pos = pos + 1
        if entry_pos >= n:
            continue
        if entry_pos <= used_until:
            continue

        entries.iloc[entry_pos] = True

        entry_price = close[entry_pos]
        entry_atr = atr_vals[entry_pos]
        if not np.isfinite(entry_atr):
            entry_atr = 0.0
        stop_level = entry_price - stop_atr * entry_atr

        exit_pos = min(entry_pos + hold_bars, n - 1)
        chosen_exit = exit_pos

        for j in range(entry_pos, exit_pos + 1):
            if low[j] <= stop_level:
                chosen_exit = j
                break

        exits.iloc[chosen_exit] = True
        used_until = chosen_exit

    return entries, exits