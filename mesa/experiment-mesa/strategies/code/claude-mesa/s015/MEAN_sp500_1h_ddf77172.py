import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_low": (4, 32, "int"),
    "n_conf": (1, 6, "int"),
    "hold_max": (6, 60, "int"),
    "n_exit": (1, 8, "int"),
}


def _next_tradeable_pos(df, pos):
    """Si la barra en la posicion `pos` corresponde a la hora 0 (no operable),
    desplaza a la siguiente barra disponible (se asume la de la 01:00)."""
    n = len(df)
    if pos >= n:
        return pos
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        while pos < n and idx[pos].hour == 0:
            pos += 1
    return pos


def indicators(df, n_low, n_conf, hold_max, n_exit):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    # (a) low[t-1] minimo estricto de las ultimas n_low barras, visto desde t
    low_shift1 = low.shift(1)
    rolling_min_low = low_shift1.rolling(window=n_low, min_periods=n_low).min()

    # (b) racha de cierres consecutivos al alza terminando en t
    up = (close > close.shift(1)).astype(int)
    reset = (up == 0)
    groups = reset.cumsum()
    up_streak = up.groupby(groups).cumcount()
    up_streak = up_streak.where(up.astype(bool), 0)
    up_streak = up_streak.astype(float)
    up_streak.iloc[0] = 0.0

    # nivel de salida: maximo de los high de las ultimas n_exit barras
    # terminando en la barra senal (incluye la barra actual)
    exit_level = high.rolling(window=n_exit, min_periods=n_exit).max()

    out = pd.DataFrame(
        {
            "rolling_min_low": rolling_min_low,
            "up_streak": up_streak,
            "exit_level": exit_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_low, n_conf, hold_max, n_exit):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    n = len(df)

    low_shift1 = low.shift(1)
    rolling_min_low = low_shift1.rolling(window=n_low, min_periods=n_low).min()
    cond_a = (low_shift1 == rolling_min_low) & rolling_min_low.notna()

    up = (close > close.shift(1)).astype(int)
    reset = (up == 0)
    groups = reset.cumsum()
    up_streak = up.groupby(groups).cumcount()
    up_streak = up_streak.where(up.astype(bool), 0)
    cond_b = up_streak >= n_conf

    setup = (cond_a & cond_b).fillna(False).to_numpy()

    exit_level = high.rolling(window=n_exit, min_periods=n_exit).max()
    exit_level_arr = exit_level.to_numpy()
    close_arr = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = None
    active_exit_level = None
    pending_close_exit = False

    for i in range(n):
        # 1) ejecutar salida programada por cruce de cierre detectado en la barra anterior
        if in_position and pending_close_exit:
            exit_pos = _next_tradeable_pos(df, i)
            if exit_pos < n:
                exits[exit_pos] = True
            in_position = False
            entry_bar = None
            active_exit_level = None
            pending_close_exit = False

        # 2) si sigue en posicion, evaluar hold_max y cruce de nivel en esta barra
        if in_position:
            bars_held = i - entry_bar
            if bars_held >= hold_max:
                exit_pos = _next_tradeable_pos(df, i)
                if exit_pos < n:
                    exits[exit_pos] = True
                in_position = False
                entry_bar = None
                active_exit_level = None
                pending_close_exit = False
            else:
                lvl = active_exit_level
                if not math.isnan(lvl) and close_arr[i] > lvl:
                    pending_close_exit = True

        # 3) si no hay posicion abierta, evaluar entrada por setup de la barra anterior
        if not in_position and i >= 1 and setup[i - 1]:
            entry_pos = _next_tradeable_pos(df, i)
            if entry_pos < n:
                entries[entry_pos] = True
                in_position = True
                entry_bar = entry_pos
                lvl = exit_level_arr[i - 1]
                active_exit_level = lvl
                pending_close_exit = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits