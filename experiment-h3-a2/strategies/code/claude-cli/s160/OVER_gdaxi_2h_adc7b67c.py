import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_cierre": (0.4, 0.9, "float"),
    "ret_min": (0.005, 0.04, "float"),
    "ret_lookback": (1, 5, "int"),
    "hold_bars": (1, 2, "int"),
    "bars_per_session": (3, 8, "int"),
}


def _session_position(df, bars_per_session):
    # Posición de la barra dentro de su sesión europea (0 = primera barra
    # de la sesión, bars_per_session-1 = última barra de la sesión),
    # asumiendo sesiones de tamaño fijo alineadas al inicio de los datos.
    n = len(df)
    idx = np.arange(n)
    pos_in_session = idx % bars_per_session
    session_id = idx // bars_per_session
    return pos_in_session, session_id


def indicators(df, pos_cierre, ret_min, ret_lookback, hold_bars, bars_per_session):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low)
    close_loc = (close - low) / rng.replace(0, np.nan)
    close_loc = close_loc.fillna(0.5)

    pos_in_session, session_id = _session_position(df, bars_per_session)
    is_last_bar_session = pd.Series(pos_in_session == (bars_per_session - 1), index=df.index)
    is_first_bar_session = pd.Series(pos_in_session == 0, index=df.index)

    # Retorno de la sesión europea medido entre cierres ya cerrados,
    # usando ret_lookback barras hacia atrás (sin usar datos futuros).
    session_return = close.pct_change(ret_lookback)

    out = pd.DataFrame(index=df.index)
    out["close_loc"] = close_loc
    out["session_return"] = session_return
    out["is_last_bar_session"] = is_last_bar_session.astype(int)
    out["is_first_bar_session"] = is_first_bar_session.astype(int)
    out["session_id"] = session_id
    return out


def generate_signals(df, pos_cierre, ret_min, ret_lookback, hold_bars, bars_per_session):
    ind = indicators(df, pos_cierre, ret_min, ret_lookback, hold_bars, bars_per_session)

    close_loc = ind["close_loc"]
    session_return = ind["session_return"]
    is_last_bar_session = ind["is_last_bar_session"].astype(bool)

    firm_close = close_loc > pos_cierre
    no_crash = session_return > -ret_min

    entries_raw = is_last_bar_session & firm_close & no_crash
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries_raw.to_numpy())

    for pos in entry_positions:
        # La entrada se ejecuta al cierre de la última barra de la sesión
        # europea (barra `pos`), por lo que la posición queda abierta a
        # partir de la barra siguiente (pos + 1), que es la primera barra
        # de la sesión europea siguiente.
        entries.iloc[pos] = True

        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            # Si no hay suficientes barras futuras para cerrar por tiempo,
            # se fuerza el cierre en la última barra disponible.
            exits.iloc[n - 1] = True

    return entries, exits