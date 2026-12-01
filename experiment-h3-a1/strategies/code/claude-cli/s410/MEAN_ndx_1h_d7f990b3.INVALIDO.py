import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_k": (0.3, 2.5, "float"),
    "gap_max": (2.0, 6.5, "float"),
    "vent_vol": (20, 150, "int"),
    "vent_tend": (5, 60, "int"),
    "hold_bars": (1, 8, "int"),
}


def _session_structure(df):
    """Deriva, sin usar información futura, la estructura de sesiones intradía:
    identificador de sesión, posición de barra dentro de la sesión y flags de
    primera/segunda/última barra."""
    idx = df.index
    session_date = pd.Series(idx.date, index=idx)
    session_id = (session_date.ne(session_date.shift(1))).cumsum()

    bar_num = df.groupby(session_id).cumcount()
    session_size = df.groupby(session_id)["close"].transform("size")

    is_first = bar_num.eq(0)
    is_second = bar_num.eq(1)
    is_last = bar_num.eq(session_size - 1)

    return session_id, bar_num, is_first, is_second, is_last


def indicators(df, gap_k, gap_max, vent_vol, vent_tend):
    close = df["close"]
    returns = close.pct_change()

    # Volatilidad horaria usando solo barras ya cerradas hasta la actual.
    vol = returns.rolling(vent_vol, min_periods=vent_vol).std()

    session_id, bar_num, is_first, is_second, is_last = _session_structure(df)

    # Cierre de cada sesión (nivel sesión), usado solo para sesiones ANTERIORES
    # a la actual: no hay fuga de información futura dentro de la sesión en curso.
    sess_close = df.groupby(session_id)["close"].last()

    # Cierre de la sesión previa completa, visto desde cada sesión.
    sess_close_prev = sess_close.shift(1)

    # Media de los `vent_tend` cierres de sesión anteriores A LA SESIÓN PREVIA
    # (excluye la sesión previa y la actual): contexto de tendencia.
    sess_trend_avg = sess_close.shift(2).rolling(vent_tend, min_periods=vent_tend).mean()

    prev_session_close = session_id.map(sess_close_prev)
    trend_avg = session_id.map(sess_trend_avg)

    gap_ret = (close - prev_session_close) / prev_session_close
    gap_z = gap_ret / vol

    out = pd.DataFrame(index=df.index)
    out["vol"] = vol
    out["prev_session_close"] = prev_session_close
    out["trend_avg"] = trend_avg
    out["gap_ret"] = gap_ret
    out["gap_z"] = gap_z
    out["bar_num"] = bar_num.astype(float)
    out["is_first"] = is_first.astype(float)
    out["is_second"] = is_second.astype(float)
    out["is_last"] = is_last.astype(float)
    return out


def generate_signals(df, gap_k, gap_max, vent_vol, vent_tend, hold_bars):
    ind = indicators(df, gap_k, gap_max, vent_vol, vent_tend)

    close_vals = df["close"].to_numpy()
    gap_z = ind["gap_z"].to_numpy()
    prev_close = ind["prev_session_close"].to_numpy()
    trend_avg = ind["trend_avg"].to_numpy()
    is_first = ind["is_first"].to_numpy().astype(bool)
    is_second = ind["is_second"].to_numpy().astype(bool)
    is_last = ind["is_last"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = (~np.isnan(gap_z)) & (~np.isnan(trend_avg)) & (~np.isnan(prev_close))

    # Condición de entrada evaluada al CIERRE de la primera barra de la sesión.
    entry_cond_first = (
        is_first
        & valid
        & (gap_z <= -gap_k)          # (1) hueco bajista relevante (normalizado por vol.)
        & (gap_z > -gap_max)         # (3) no es un evento extremo
        & (prev_close > trend_avg)   # (2) contexto de tendencia intacto
    )

    in_position = False
    entry_idx = -1
    pending_entry = False

    for i in range(n):
        # --- Gestión de salidas de una posición ya abierta ---
        if in_position:
            bars_held = i - entry_idx
            cond_gap_closed = close_vals[i] >= prev_close[entry_idx]
            cond_hold = bars_held >= hold_bars
            cond_forced = is_last[i]
            if cond_gap_closed or cond_hold or cond_forced:
                exits[i] = True
                in_position = False
                entry_idx = -1
                pending_entry = False

        # --- Gestión de la señal de entrada (sin reentrada si hay posición abierta) ---
        if not in_position:
            if is_first[i]:
                pending_entry = bool(entry_cond_first[i])
            elif pending_entry and is_second[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                pending_entry = False
            elif not is_second[i]:
                pending_entry = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits