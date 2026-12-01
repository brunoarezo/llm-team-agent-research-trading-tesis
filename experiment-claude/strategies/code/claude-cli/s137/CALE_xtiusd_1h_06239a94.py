import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 15, "int"),
    "ret_min": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 6, "int"),
    "hora_inicio_sesion": (8, 11, "int"),
}


def indicators(df, hora_entrada, ret_min, atr_n, hold_bars, hora_inicio_sesion):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hour = df.index.hour
    hour_series = pd.Series(hour, index=df.index)

    session_start_mask = hour_series == hora_inicio_sesion
    session_day = pd.Series(df.index.date, index=df.index)

    session_open = close.where(session_start_mask).groupby(session_day).ffill()

    cum_return = close - session_open
    cum_return_atr = cum_return / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["session_open"] = session_open
    out["cum_return"] = cum_return
    out["cum_return_atr"] = cum_return_atr
    out["hour"] = hour_series
    return out


def generate_signals(df, hora_entrada, ret_min, atr_n, hold_bars, hora_inicio_sesion):
    ind = indicators(df, hora_entrada, ret_min, atr_n, hold_bars, hora_inicio_sesion)

    hour_series = ind["hour"]
    cum_return_atr = ind["cum_return_atr"]

    is_entry_hour = hour_series == hora_entrada
    weakness = cum_return_atr <= -ret_min

    entries = (is_entry_hour & weakness).fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits = pd.Series(False, index=df.index)

    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]

    if len(exit_positions) > 0:
        exit_flags = np.zeros(n, dtype=bool)
        exit_flags[exit_positions] = True
        exits = pd.Series(exit_flags, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits