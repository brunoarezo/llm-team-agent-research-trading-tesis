import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "hold_bars": (10, 30, "int"),
}


def indicators(df, ma_n, hold_bars):
    close = df["close"].astype(float)
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    # Sesión de contado de Tokio ~ 09:00-15:00 JST = 00:00-06:00 UTC
    # (se asume índice en UTC). La barra que abre a las 05:00 UTC es la
    # última barra horaria cuyo cierre coincide con el cierre de Tokio.
    is_tokyo_close_bar = (hour == 5.0).astype(float)

    above_ma = (close > sma).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["hour"] = hour
    out["is_tokyo_close_bar"] = is_tokyo_close_bar
    out["above_ma"] = above_ma
    return out


def generate_signals(df, ma_n, hold_bars):
    n = len(df)
    close = df["close"].astype(float)
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    is_tokyo_close_bar = (hour == 5)
    trend_up = close > sma

    raw_entries = (is_tokyo_close_bar & trend_up).fillna(False)

    positions = np.arange(n)
    has_room = (positions + hold_bars) < n
    has_room_series = pd.Series(has_room, index=df.index)

    entries = (raw_entries & has_room_series)
    entries = pd.Series(entries.to_numpy(copy=True), index=df.index)

    exits = pd.Series(np.zeros(n, dtype=bool), index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_idx = entry_idx + hold_bars
    valid = exit_idx < n
    exit_idx = exit_idx[valid]
    if exit_idx.size > 0:
        exit_mask = np.zeros(n, dtype=bool)
        exit_mask[exit_idx] = True
        exits = pd.Series(exit_mask, index=df.index)

    return entries, exits