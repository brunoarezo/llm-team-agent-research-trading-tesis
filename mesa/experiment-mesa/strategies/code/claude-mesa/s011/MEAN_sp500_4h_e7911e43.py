import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_days": (1, 6, "int"),
    "depth_atr": (0.1, 0.8, "float"),
    "target_atr": (0.4, 1.6, "float"),
    "hold_max": (6, 24, "int"),
}


def _session_id(df):
    # Jornada de broker: bloque de 6 barras (00:00,04:00,08:00,12:00,16:00,20:00)
    # Se asume frecuencia 4h regular y sin huecos; se numeran las barras consecutivamente.
    bar_idx = np.arange(len(df))
    return bar_idx // 6


def indicators(df, n_days, depth_atr, target_atr, hold_max):
    n = len(df)
    low = df["low"].values
    high = df["high"].values

    session = _session_id(df)
    n_sessions = session[-1] + 1 if n > 0 else 0

    # Para cada barra, necesitamos el minimo y rango medio de las n_days jornadas
    # COMPLETAS anteriores a la jornada en curso (no incluye la jornada actual).
    window_bars = 6 * n_days

    # Precalculamos el minimo de low y la media de (high-low) por jornada (6 barras).
    session_min_low = np.full(n_sessions, np.nan)
    session_mean_range = np.full(n_sessions, np.nan)
    bar_range = high - low
    for s in range(n_sessions):
        mask = session == s
        session_min_low[s] = np.min(low[mask])
        session_mean_range[s] = np.mean(bar_range[mask])

    level = np.full(n, np.nan)
    scale = np.full(n, np.nan)

    for s in range(n_sessions):
        if s < n_days:
            continue  # no hay suficientes jornadas completas previas
        prev_sessions = range(s - n_days, s)
        mins = session_min_low[list(prev_sessions)]
        ranges = session_mean_range[list(prev_sessions)]
        lvl = np.min(mins)
        scl = np.mean(ranges)
        mask = session == s
        level[mask] = lvl
        scale[mask] = scl

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["scale"] = scale
    out["session_id"] = session
    out["bar_in_session"] = np.arange(n) % 6
    return out


def generate_signals(df, n_days, depth_atr, target_atr, hold_max):
    n = len(df)
    ind = indicators(df, n_days, depth_atr, target_atr, hold_max)

    level = ind["level"].values
    scale = ind["scale"].values
    bar_in_session = ind["bar_in_session"].values

    low = df["low"].values
    close = df["close"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = (~np.isnan(level)) & (~np.isnan(scale)) & (scale > 0)
    raw_signal = np.zeros(n, dtype=bool)
    raw_signal[valid] = low[valid] <= (level[valid] - depth_atr * scale[valid])

    # Excluir la barra de medianoche (bar_in_session == 0) como entrada; no se arrastra.
    is_midnight = bar_in_session == 0
    candidate_entry = raw_signal & (~is_midnight)

    in_position = False
    entry_price = 0.0
    entry_u = 0.0
    bars_held = 0
    pending_exit_deferred = False  # si la salida cayera en medianoche, se traslada

    for t in range(n):
        if in_position:
            bars_held += 1
            hit_target = close[t] >= entry_price + target_atr * entry_u
            hit_time = bars_held >= hold_max
            hit_stop = close[t] <= entry_price - 1.5 * entry_u

            should_exit = hit_target or hit_time or hit_stop

            if pending_exit_deferred:
                # Ya se decidio salir antes pero cayo en medianoche; salimos ahora.
                exits[t] = True
                in_position = False
                pending_exit_deferred = False
                continue

            if should_exit:
                if bar_in_session[t] == 0:
                    # Trasladar liquidacion a la siguiente barra (04:00)
                    pending_exit_deferred = True
                else:
                    exits[t] = True
                    in_position = False
            continue

        if not in_position and candidate_entry[t]:
            entries[t] = True
            in_position = True
            entry_price = close[t]
            entry_u = scale[t]
            bars_held = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)