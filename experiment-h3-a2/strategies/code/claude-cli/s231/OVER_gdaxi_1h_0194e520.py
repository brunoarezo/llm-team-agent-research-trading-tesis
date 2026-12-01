import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (13, 21, "int"),
    "pos_min": (0.2, 0.8, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_cierre, pos_min, hold_bars):
    idx = df.index
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Barra de cierre de sesión: la que cae en la hora fija hora_cierre.
    # Se decide únicamente con el timestamp de la propia barra, sin mirar el futuro.
    is_close_bar = pd.Series(idx.hour == hora_cierre, index=idx)

    # El id de sesión se incrementa justo DESPUÉS de la barra de cierre
    # (shift hacia adelante = usa solo información pasada), de modo que la
    # barra de cierre todavía pertenece a la sesión que está terminando.
    session_id = is_close_bar.shift(1, fill_value=False).cumsum()

    # Máximo/mínimo acumulados DENTRO de cada sesión: en cada barra solo usan
    # datos de esa sesión hasta la barra actual (causal). En la barra de
    # cierre coinciden con el máximo/mínimo de la sesión completa.
    session_high_so_far = high.groupby(session_id).cummax()
    session_low_so_far = low.groupby(session_id).cummin()
    rango_sesion = session_high_so_far - session_low_so_far

    posicion_cierre = pd.Series(
        np.where(rango_sesion > 0, (close - session_low_so_far) / rango_sesion, np.nan),
        index=idx,
    )

    # Posición (1-indexada) de cada barra dentro de su sesión (causal: cuenta
    # solo barras ya vistas de esa misma sesión).
    bar_in_session = close.groupby(session_id).cumcount() + 1

    out = pd.DataFrame(index=idx)
    out["posicion_cierre"] = posicion_cierre
    out["rango_sesion"] = rango_sesion
    out["bar_in_session"] = bar_in_session.astype(float)
    out["is_close_bar"] = is_close_bar.astype(float)
    out["session_id"] = session_id.astype(float)
    return out


def generate_signals(df, hora_cierre, pos_min, hold_bars):
    ind = indicators(df, hora_cierre, pos_min, hold_bars)

    is_close_bar = ind["is_close_bar"] > 0.5
    posicion_cierre = ind["posicion_cierre"]
    session_id = ind["session_id"].astype(int)
    bar_in_session = ind["bar_in_session"].astype(int)

    # Entrada: en la barra de cierre de la sesión ya terminada, si el cierre
    # quedó en el tramo alto/medio del rango de esa sesión.
    entries = is_close_bar & (posicion_cierre > pos_min)
    entries = entries.fillna(False)

    # Para cada sesión, ¿hubo señal de entrada en su barra de cierre?
    entry_flag_per_session = entries.groupby(session_id).max()

    # Cada barra mira si LA SESIÓN ANTERIOR (ya completada) generó entrada.
    prev_session_id = session_id - 1
    prev_session_entry = prev_session_id.map(entry_flag_per_session).fillna(False).astype(bool)

    # Salida: en el cierre de la barra número hold_bars de la sesión
    # siguiente a aquella en que se generó la entrada.
    exits = prev_session_entry & (bar_in_session == hold_bars)
    exits = exits.fillna(False)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits