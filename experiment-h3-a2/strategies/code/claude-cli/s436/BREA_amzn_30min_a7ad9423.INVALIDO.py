import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "or_bars": (1, 4, "int"),
    "buffer_atr": (0.0, 0.5, "float"),
    "stop_atr": (0.75, 2.0, "float"),
    "atr_bars": (13, 52, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, or_bars, buffer_atr, stop_atr, atr_bars):
    session = _session_id(df.index)

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_bars, min_periods=atr_bars).mean()

    bar_in_session = df.groupby(session).cumcount() if hasattr(df.groupby(session), "cumcount") else None
    # cumcount no existe para groupby de Series externo directamente; se calcula manual
    bar_in_session = pd.Series(range(len(df)), index=df.index)
    bar_in_session = bar_in_session.groupby(session).rank(method="first").astype(int) - 1

    session_size = session.groupby(session).transform("count")
    bars_per_session = session.map(session.value_counts())

    # Máximo del rango de apertura: solo usando las primeras or_bars barras ya vistas,
    # propagado hacia adelante dentro de la sesión (sin mirar al futuro).
    is_or_bar = bar_in_session < or_bars
    or_high_running = df["high"].where(is_or_bar).groupby(session).cummax()
    or_high = or_high_running.groupby(session).ffill()

    is_last_bar_of_session = bar_in_session == (bars_per_session - 1)

    breakout_level = or_high + buffer_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_in_session"] = bar_in_session
    out["bars_per_session"] = bars_per_session
    out["or_high"] = or_high
    out["breakout_level"] = breakout_level
    out["is_last_bar_of_session"] = is_last_bar_of_session
    out["is_or_bar"] = is_or_bar
    return out


def generate_signals(df, or_bars, buffer_atr, stop_atr, atr_bars):
    ind = indicators(df, or_bars, buffer_atr, stop_atr, atr_bars)
    session = _session_id(df.index)

    close = df["close"]
    atr = ind["atr"]
    or_high = ind["or_high"]
    breakout_level = ind["breakout_level"]
    is_last_bar = ind["is_last_bar_of_session"]
    is_or_bar = ind["is_or_bar"]

    valid = atr.notna() & or_high.notna()

    raw_entry = valid & (~is_or_bar) & (~is_last_bar) & (close > breakout_level)

    # Una sola entrada por sesión: solo la primera barra válida de cada sesión dispara.
    already_entered = raw_entry.groupby(session).cumsum()
    entries = raw_entry & (already_entered == 1)

    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    current_session = None

    sessions_arr = session.values
    close_arr = close.values
    low_arr = df["low"].values
    atr_arr = atr.values
    entries_arr = entries.values
    is_last_arr = is_last_bar.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        sess = sessions_arr[i]
        if current_session is None or sess != current_session:
            # Nueva sesión: cualquier posición abierta ya debió cerrarse en la última
            # barra de la sesión anterior. Reset defensivo.
            in_position = False
            entry_price = np.nan
            entry_atr = np.nan
            current_session = sess

        if in_position:
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = low_arr[i] < stop_level
            if hit_stop or is_last_arr[i]:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits