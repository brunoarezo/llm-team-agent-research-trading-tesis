import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_offset": (0, 2, "int"),
    "min_bars_session": (5, 15, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, entry_offset, min_bars_session):
    sess = _session_id(df.index)

    # posición de la barra dentro de su sesión (0-based) y tamaño de sesión
    pos_in_session = sess.groupby(sess).cumcount()
    session_size = sess.map(sess.value_counts())

    # índice de la última barra de cada sesión (usable) y de la penúltima ajustada por offset
    last_idx_of_session = pos_in_session.groupby(sess).transform("max")
    target_entry_pos = last_idx_of_session - 1 - entry_offset

    # retorno acumulado de la sesión hasta la barra actual (con datos ya cerrados,
    # es decir, usando el close de la barra actual respecto a la apertura de la sesión,
    # ambos ya conocidos al cierre de la barra actual)
    open_of_session = df["open"].groupby(sess.values).transform("first")
    cum_session_return = (df["close"] / open_of_session) - 1.0

    out = pd.DataFrame(index=df.index)
    out["pos_in_session"] = pos_in_session.values
    out["session_size"] = session_size.values
    out["last_idx_of_session"] = last_idx_of_session.values
    out["target_entry_pos"] = target_entry_pos.values
    out["cum_session_return"] = cum_session_return.values
    return out


def generate_signals(df, entry_offset, min_bars_session):
    ind = indicators(df, entry_offset, min_bars_session)

    valid_session = ind["session_size"] >= min_bars_session

    is_entry_bar = (ind["pos_in_session"] == ind["target_entry_pos"]) & valid_session
    is_exit_bar = (ind["pos_in_session"] == ind["last_idx_of_session"]) & valid_session

    positive_session_so_far = ind["cum_session_return"] > 0.0

    entries = is_entry_bar & positive_session_so_far
    exits = is_exit_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    entries.index = df.index
    exits.index = df.index

    return entries, exits