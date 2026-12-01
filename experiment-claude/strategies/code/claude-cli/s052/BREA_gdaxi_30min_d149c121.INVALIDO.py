import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_buffer": (0.05, 1.0, "float"),
    "rango_max": (1.0, 6.0, "float"),
    "stop_atr": (1.0, 6.0, "float"),
}


def _session_id(index):
    # Un id por jornada de trading (fecha calendario de cada barra).
    return pd.Series(index.date, index=index)


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _night_block_levels(df, session_id):
    # Para cada barra, calcula el max/min del "bloque nocturno" (barras que
    # pertenecen a una sesion anterior a la sesion actual) usando SOLO
    # informacion ya cerrada hasta la barra previa. No se usa nada de la
    # sesion actual, evitando fuga de datos.
    is_new_session = session_id != session_id.shift(1)
    # Marca del inicio de la sesion actual dentro del array
    session_start_pos = pd.Series(np.arange(len(df)), index=df.index)
    session_start_pos = session_start_pos.where(is_new_session).ffill()

    high_vals = df["high"].values
    low_vals = df["low"].values
    n = len(df)
    night_high = np.full(n, np.nan)
    night_low = np.full(n, np.nan)
    night_range = np.full(n, np.nan)

    start_positions = session_start_pos.values.astype(int)
    # Para cada sesion, el bloque nocturno son las barras entre el fin de la
    # sesion previa y el inicio de la sesion actual (incluido). Calculamos,
    # solo en la barra de inicio de cada sesion, el max/min de todas las
    # barras desde el fin de la sesion anterior hasta esa barra de inicio
    # (inclusive), y ese valor se propaga (ffill) al resto de barras de la
    # sesion actual sin mirar hacia el futuro.
    unique_starts = np.unique(start_positions)
    prev_session_end = -1
    # Necesitamos recorrer las sesiones en orden temporal
    starts_sorted = np.sort(unique_starts)
    night_high_at_start = {}
    night_low_at_start = {}
    for s in starts_sorted:
        if prev_session_end >= 0:
            block_high = high_vals[prev_session_end:s + 1]
            block_low = low_vals[prev_session_end:s + 1]
            night_high_at_start[s] = np.max(block_high)
            night_low_at_start[s] = np.min(block_low)
        else:
            night_high_at_start[s] = np.nan
            night_low_at_start[s] = np.nan
        prev_session_end = s

    for i in range(n):
        s = start_positions[i]
        night_high[i] = night_high_at_start.get(s, np.nan)
        night_low[i] = night_low_at_start.get(s, np.nan)

    night_range = night_high - night_low
    return (
        pd.Series(night_high, index=df.index),
        pd.Series(night_low, index=df.index),
        pd.Series(night_range, index=df.index),
        session_start_pos,
    )


def indicators(df, atr_n, k_buffer, rango_max, stop_atr):
    atr = _atr(df, atr_n)
    session_id = _session_id(df.index)
    night_high, night_low, night_range, session_start_pos = _night_block_levels(df, session_id)

    breakout_level = night_high + k_buffer * atr
    range_ok = night_range < (rango_max * atr)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["night_range"] = night_range
    out["breakout_level"] = breakout_level
    out["range_ok"] = range_ok.astype(float)
    out["session_start_pos"] = session_start_pos
    return out


def generate_signals(df, atr_n, k_buffer, rango_max, stop_atr):
    ind = indicators(df, atr_n, k_buffer, rango_max, stop_atr)
    session_id = _session_id(df.index)
    is_new_session = (session_id != session_id.shift(1)).values

    n = len(df)
    close = df["close"].values
    night_high = ind["night_high"].values
    breakout_level = ind["breakout_level"].values
    atr = ind["atr"].values
    range_ok = ind["range_ok"].values.astype(bool)
    session_start_pos = ind["session_start_pos"].values.astype(int)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    already_entered_today = False
    current_session_start = -1

    for i in range(n):
        if is_new_session[i]:
            already_entered_today = False
            current_session_start = session_start_pos[i]

        if in_position:
            # (a) cierre por debajo del maximo nocturno roto -> falsa ruptura
            exit_signal = False
            if not np.isnan(night_high[i]) and close[i] < night_high[i]:
                exit_signal = True
            # (b) stop de proteccion
            if not np.isnan(stop_price) and close[i] <= stop_price:
                exit_signal = True
            # (c) cierre forzoso al final de la sesion (ultima barra antes de
            # que empiece la siguiente sesion, o ultima barra del dataset)
            is_last_bar_of_session = (i == n - 1) or is_new_session[i + 1] if i + 1 < n else True
            if is_last_bar_of_session:
                exit_signal = True

            if exit_signal:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
        else:
            if (
                not already_entered_today
                and not np.isnan(breakout_level[i])
                and range_ok[i]
                and close[i] > breakout_level[i]
            ):
                entries[i] = True
                in_position = True
                already_entered_today = True
                entry_price = close[i]
                stop_price = entry_price - stop_atr * atr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s